// qwen4exp family: the stream mixer (hyper-connections read) as ONE persistent launch instead of three
// (k_hc_norm, the down/inject window product, k_hc_mix; engine/kernels hc.cuh and wgemv_epi.cuh).
//
// The three phases are a queue of items taken in order from one counter in global memory:
//   A  (copy k, token c) for every copy and every column of the recorded width: the RMS norm of that copy, as floats
//      (xn) and 8-bit blocks (xq), exactly k_hc_norm's block for (k, c);
//   B  8 product items at a time (an item: one (row, split-K part) of the down/inject matrix for every token, exactly
//      k_wgemv_epi's warp item), after every A item is done;
//   C  32 positions of the width, after every B item is done: the down parts' silu as 8-bit blocks, the up product, the
//      gated mean, h and hq, exactly k_hc_mix's block (item 0 also the inject shares).
// Every item's arithmetic is the separate kernels' own, in the same order, so the outputs are bit-identical to them.
//
// A block waits only for items taken before the one it holds, and items are taken in queue order by blocks that are all
// resident (grid <= one block an SM), so the waits always end; they are bounded anyway (an unanswered wait gives up and
// sets ctr[4], never hangs). On the host emulator blocks run one after another: the first block takes every item in
// order, so each wait is already met when reached. The last block out puts the counters back to 0 for the next launch.
#pragma once
#include "../../kernels/hc.cuh"
#include "../../kernels/wgemv_epi.cuh"
#include "../../kernels/gdn.cuh"

namespace tlm {
namespace q4x {

struct HcFusedArgs {
    HcNormArgs na;              // phase A (n_dev: the window's width)
    WgemvEpiArgs pb;            // phase B: the down / inject segments of one weight type
    HcMixArgs pc;               // phase C
    int W;                      // the recorded width (the A items: HC x W)
    int nb;                     // B items: ceil(wepi_items(pb) / 8)
    unsigned * ctr;             // [5]: queue, A done, B done, blocks out, gave up (0 before and after a launch)
};

static __device__ __forceinline__ void hcf_wait(const unsigned * c, unsigned target, unsigned * gave_up) {
    if (threadIdx.x == 0) {
        long long spins = 0;
        while (*(const volatile unsigned *) c < target)
            if (++spins > (1LL << 31)) { *gave_up = 1u; break; }
        __threadfence();
    }
    __syncthreads();
}
static __device__ __forceinline__ void hcf_done(unsigned * c) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) atomicAdd(c, 1u);
}

// 256 threads (8 warps), grid <= the card's SMs. Dynamic shared memory: hc_fused_smem(rank).
// TD: the down / inject weights' type, TU: the up weights' type (formats without code books in shared memory).
template <int TD, int TU>
__global__ void __launch_bounds__(256) k_hc_fused(const HcFusedArgs p) {
    static_assert(GridOf<TD>::v < 0 && GridOf<TU>::v < 0, "the fused mixer reads formats without code books");
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED float scratch[32];
    TLM_SHARED float hs[kWinMax][32];
    TLM_SHARED int s_item;
    A8g * zq = (A8g *) smem;                                    // [kWinMax][rank / 32]
    const Tabs none{nullptr};
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.na.n_dev);
    const int HC = p.na.HC, E = p.na.E;
    const int nA = HC * p.W, nB = p.nb, nC = E / 32, total = nA + nB + nC;
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    for (;;) {
        if (threadIdx.x == 0) s_item = (int) atomicAdd(p.ctr, 1u);
        __syncthreads();
        const int it = s_item;
        __syncthreads();
        if (it >= total) break;
        if (it < nA) {                                          // ---- A: copy k of token c, normed ----
            const HcNormArgs & a = p.na;
            const int k = it / p.W, c = it % p.W;
            if (c < n) {
                const float * x = a.X + (size_t) c * a.X_stride + (size_t) k * E;
                float ss = 0.0f;
                for (int i = (int) threadIdx.x; i < E; i += (int) blockDim.x) ss = tlm_fma(x[i], x[i], ss);
                ss = block_sum(ss, scratch);
                const float r = k_rsqrt(ss / (float) E + a.eps);
                for (int i = (int) threadIdx.x; i < E; i += (int) blockDim.x) {
                    const size_t j = (size_t) k * E + i;
                    const float v = x[i] * r * a.w[j];
                    a.xn[(size_t) c * a.xn_stride + j] = v;
                    a8_put(a.xq + (size_t) c * a.xq_stride + j / 32, v);
                }
            }
            hcf_done(p.ctr + 1);
        } else if (it < nA + nB) {                              // ---- B: 8 (row, part) items of the down / inject product ----
            hcf_wait(p.ctr + 1, (unsigned) nA, p.ctr + 4);
            const int wi = (it - nA) * nw + wid;
            if (wi < wepi_items(p.pb)) wepi_item<TD>(p.pb, wi, n, none);
            hcf_done(p.ctr + 2);
        } else {                                                // ---- C: 32 positions of h ----
            hcf_wait(p.ctr + 2, (unsigned) nB, p.ctr + 4);
            const HcMixArgs & q = p.pc;
            const int bx = it - nA - nB;
            const int rb = q.rank / 32;
            for (int i = wid; i < n * rb; i += nw) {
                const int c = i / rb, b = i % rb;
                float z = 0.0f;
                for (int pp = 0; pp < q.parts; ++pp) z += q.sd[((size_t) c * q.parts + pp) * q.sd_stride + 32 * b + lane];
                a8_put(zq + c * rb + b, k_silu(z));
            }
            if (q.injf && bx == 0 && (int) threadIdx.x < n * q.HC) {
                const int c = (int) threadIdx.x / q.HC, k = (int) threadIdx.x % q.HC;
                float z = 0.0f;
                for (int pp = 0; pp < q.parts; ++pp) z += q.inj[((size_t) c * q.parts + pp) * q.inj_stride + k];
                q.injf[(size_t) c * q.injf_stride + k] = 2.0f * k_sigm(z);
            }
            __syncthreads();
            const int k = lane / 8, sub = lane % 8;
            int coff[kWinMax];
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) coff[c] = c * rb;
            for (int i = 0; i < 32 / nw; ++i) {
                const int el = wid * (32 / nw) + i, e = bx * 32 + el;
                float acc[kWinMax];
#pragma unroll
                for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
                if (k < q.HC) WLane<TU, 8>::run(q.up + ((int64_t) k * q.E + e) * q.up_row_bytes, 0, rb, sub, n, zq, coff, none, acc);
                wreduce<8>(acc, n);
#pragma unroll
                for (int c = 0; c < kWinMax; ++c) {
                    if (c < n) {
                        float v = k < q.HC ? k_sigm(acc[c] * q.up_scale) * q.xn[(size_t) c * q.xn_stride + (size_t) k * q.E + e] : 0.0f;
                        v += tlm_shfl_xor(v, 8);
                        v += tlm_shfl_xor(v, 16);
                        if (lane == 0) hs[c][el] = v * q.s;
                    }
                }
            }
            __syncthreads();
            for (int c = wid; c < n; c += nw) {
                const float v = hs[c][lane];
                q.h[(size_t) c * q.h_stride + bx * 32 + lane] = v;
                a8_put(q.hq + (size_t) c * q.hq_stride + bx, v);
            }
            __syncthreads();
        }
    }
    if (threadIdx.x == 0 && atomicAdd(p.ctr + 3, 1u) == gridDim.x - 1) {   // the last block out: counters back to 0
        p.ctr[0] = 0u; p.ctr[1] = 0u; p.ctr[2] = 0u; p.ctr[3] = 0u;
        __threadfence();
    }
    tlm_pdl_trigger();
}
// ---- The DeltaNet layer's middle as ONE persistent launch (instead of 3-4): the same queue scheme, 128 threads ----
//   P1  4 (row) items of the input product (qkvz with the causal convolution in its epilogue, beta/alpha), exactly
//       k_wgemv_epi's warp items;
//   P2  after every P1 item: the recurrence blocks (value head iv, quarter by) exactly k_gdn's (the gated norm by the
//       last quarter of a head, through its counter), and, when the window writes the state (plain steps), 128 rows
//       of the convolution state's advance each, exactly k_gdn_conv_commit's;
//   P3  after every P2 item: 4 items of the output product (WE_INJECT into the stream copies), exactly k_wgemv_epi's.
struct GdnMidArgs {
    WgemvEpiArgs pin;           // P1 (WE_CONV / WE_STORE segments of one type)
    GdnArgs g;                  // P2: the recurrence
    int write;                  // 1: k_gdn<1,1> and the convolution advance (a plain step), 0: k_gdn<1,0> (an undo window)
    float * conv_state; const float * raw; int raw_stride, cd, kc; const int * acc_dev;   // the convolution advance
    WgemvEpiArgs pout;          // P3
    int n1, n3;                 // P1 / P3 items (4 warp items each)
    unsigned * ctr;             // [6]: queue, P1 done, P2 done, blocks out, gave up (0 before and after)
};

template <int TI, int TO>
__global__ void __launch_bounds__(128) k_gdn_mid(const GdnMidArgs p) {
    static_assert(GridOf<TI>::v < 0 && GridOf<TO>::v < 0, "the fused DeltaNet middle reads formats without code books");
    TLM_SHARED int s_item;
    const Tabs none{nullptr};
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.pin.n_dev);
    const int nw = (int) blockDim.x / TLM_WS, wid = (int) threadIdx.x / TLM_WS;
    const int ng = p.g.Hv * 4, ncv = p.write ? (p.cd + (int) blockDim.x - 1) / (int) blockDim.x : 0;
    const int n2 = ng + ncv, total = p.n1 + n2 + p.n3;
    for (;;) {
        if (threadIdx.x == 0) s_item = (int) atomicAdd(p.ctr, 1u);
        __syncthreads();
        const int it = s_item;
        __syncthreads();
        if (it >= total) break;
        if (it < p.n1) {
            const int wi = it * nw + wid;
            if (wi < wepi_items(p.pin)) wepi_item<TI>(p.pin, wi, n, none);
            hcf_done(p.ctr + 1);
        } else if (it < p.n1 + n2) {
            hcf_wait(p.ctr + 1, (unsigned) p.n1, p.ctr + 4);
            const int j = it - p.n1;
            if (j < ng) {
                if (p.write) gdn_run<true, true>(p.g, j / 4, j % 4, 4);
                else gdn_run<true, false>(p.g, j / 4, j % 4, 4);
            } else {
                const int a = *p.acc_dev < 0 ? 0 : *p.acc_dev > kWinMax ? kWinMax : *p.acc_dev;
                const int r = (j - ng) * (int) blockDim.x + (int) threadIdx.x;
                if (r < p.cd && a > 0) gdn_conv_commit_row(p.conv_state, p.raw, p.raw_stride, p.kc, a, r);
            }
            hcf_done(p.ctr + 2);
        } else {
            hcf_wait(p.ctr + 2, (unsigned) n2, p.ctr + 4);
            const int wi = (it - p.n1 - n2) * nw + wid;
            if (wi < wepi_items(p.pout)) wepi_item<TO>(p.pout, wi, n, none);
            __syncthreads();
        }
    }
    if (threadIdx.x == 0 && atomicAdd(p.ctr + 3, 1u) == gridDim.x - 1) {
        p.ctr[0] = 0u; p.ctr[1] = 0u; p.ctr[2] = 0u; p.ctr[3] = 0u;
        __threadfence();
    }
    tlm_pdl_trigger();
}

static inline size_t hc_fused_smem(int rank) { return (size_t) kWinMax * (rank / 32) * sizeof(A8g); }

} // namespace q4x
} // namespace tlm
