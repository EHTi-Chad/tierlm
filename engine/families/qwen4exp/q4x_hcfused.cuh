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

// SH: a window of several conversations (write is 1)
template <int TI, int TO, bool SH = false>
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
                if (SH) gdn_run_v2<true, true, true>(p.g, j / 4, j % 4, 4);
                else if (p.write) gdn_run<true, true>(p.g, j / 4, j % 4, 4);
                else gdn_run<true, false>(p.g, j / 4, j % 4, 4);
            } else {
                const int a = *p.acc_dev < 0 ? 0 : *p.acc_dev > kWinMax ? kWinMax : *p.acc_dev;
                const int r = (j - ng) * (int) blockDim.x + (int) threadIdx.x;
                if (SH) { if (r < p.cd) gdn_conv_commit_row_sh(p.conv_state, p.pin.sh, p.pin.sh_stride, p.raw, p.raw_stride, p.kc, n, r); }
                else if (r < p.cd && a > 0) gdn_conv_commit_row(p.conv_state, p.raw, p.raw_stride, p.kc, a, r);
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

// ---- The mixer's first half as ONE launch with a plain grid (no queue): k_hc_norm folded into the down/inject
// product. Block (8 row items, part k) with 256 threads: it computes the RMS of copy k for every token exactly as
// k_hc_norm's block (same strided loop, same block sum), rounds the normed copy into 8-bit blocks in shared memory
// exactly as k_hc_norm writes them, then each warp takes one (row, part k) item of the product exactly as k_wgemv_epi
// (same lane mapping, same reduction, same epilogue). The blocks of x = 0 also store the floats xn for k_hc_mix.
// Bit-identical to k_hc_norm + the product. Needs split-K parts == HC (one part a copy) and E / 32 units a part.
// Grid (ceil(rows / 8), HC); dynamic shared memory hc_down_smem(W, E).
template <int TD>
__global__ void __launch_bounds__(256) k_hc_down(const HcNormArgs na, const WgemvEpiArgs p) {
    static_assert(GridOf<TD>::v < 0, "k_hc_down reads formats without code books");
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED float hd_part[kWinMax][32];
    TLM_SHARED float hd_r[kWinMax];
    A8g * xs = (A8g *) smem;                                    // [c][E / 32]: copy k of token c, 8-bit
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = win_n(na.n_dev);
    const int k = (int) blockIdx.y, E = na.E, ub = E / 32;
    // every token's sum of squares at once (one round of barriers for the window, not one a token): per token the same
    // sequence of operations as k_hc_norm's block_sum (each thread's strided partial, the warp butterfly, the butterfly
    // over the warps' partials), so the same r
    {
        float ssv[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) ssv[c] = 0.0f;
        for (int i = (int) threadIdx.x; i < E; i += (int) blockDim.x) {
#pragma unroll
            for (int c = 0; c < kWinMax; ++c)
                if (c < n) { const float xv = na.X[(size_t) c * na.X_stride + (size_t) k * E + i]; ssv[c] = tlm_fma(xv, xv, ssv[c]); }
        }
        const int lane = tlm_lane(), w = (int) threadIdx.x / TLM_WS, nw8 = (int) blockDim.x / TLM_WS;
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) if (c < n) ssv[c] = tlm_warp_sum(ssv[c]);
        if (lane == 0)
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) if (c < n) hd_part[c][w] = ssv[c];
        __syncthreads();
        if ((int) threadIdx.x < TLM_WS)
#pragma unroll
            for (int c = 0; c < kWinMax; ++c)
                if (c < n) { const float t = tlm_warp_sum(lane < nw8 ? hd_part[c][lane] : 0.0f); if (lane == 0) hd_r[c] = k_rsqrt(t / (float) E + na.eps); }
        __syncthreads();
    }
    for (int i = (int) threadIdx.x; i < E; i += (int) blockDim.x) {
        const size_t j = (size_t) k * E + i;
        const float wj = na.w[j];
        for (int c = 0; c < n; ++c) {
            const float v = na.X[(size_t) c * na.X_stride + (size_t) k * E + i] * hd_r[c] * wj;
            if (blockIdx.x == 0) na.xn[(size_t) c * na.xn_stride + j] = v;
            a8_put(xs + c * ub + i / 32, v);
        }
    }
    __syncthreads();
    const int wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    int row = (int) blockIdx.x * nw + wid, si = 0;
    int rows = 0;
    for (int i = 0; i < p.nseg; ++i) rows += p.s[i].rows;
    if (row >= rows) return;
    while (si + 1 < p.nseg && row >= p.s[si].rows) { row -= p.s[si].rows; ++si; }
    const WSeg & sg = p.s[si];
    const int upp = p.k / 32 / p.parts;                         // == ub
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c * ub;
    float acc[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
    const uint8_t * rp = sg.w + (int64_t) row * sg.row_bytes;
    const int pb = upp * W<TD>::BYTES / W<TD>::UPB;             // the part's bytes
    if (TD == T_Q8_0 && pb % 16 == 0 && ((uintptr_t) rp + (size_t) k * pb) % 16 == 0) {
        // the part's bytes through shared memory with 16-byte loads (see k_wgemv_q8s), then the same arithmetic
        uint8_t * st = (uint8_t *) (xs + (size_t) n * ub) + (size_t) wid * pb;
        const int4 * src = (const int4 *) (rp + (size_t) k * pb);
        for (int q = tlm_lane(); q < pb / 16; q += TLM_WS) { const int4 t = src[q]; int4 * d = (int4 *) st + q; d->x = t.x; d->y = t.y; d->z = t.z; d->w = t.w; }
        tlm_warp_barrier();
        for (int u = tlm_lane(); u < upp; u += TLM_WS) {
            const uint8_t * blk = st + (size_t) u * 34;
            const Dq w0 = W<T_Q8_0>::dq(blk, 0, 0, Tabs{nullptr});
            const Dq w1 = W<T_Q8_0>::dq(blk, 0, 1, Tabs{nullptr});
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) {
                if (c < n) {
                    const A8g & a = xs[c * ub + u];
                    acc[c] = dq_dot<false>(w0, a, 0, acc[c]);
                    acc[c] = dq_dot<false>(w1, a, 1, acc[c]);
                }
            }
        }
    } else
        WLane<TD, TLM_WS>::run(rp, k * upp, (k + 1) * upp, tlm_lane(), n, xs - (size_t) k * upp, coff, Tabs{nullptr}, acc);
    wreduce<TLM_WS>(acc, n);
    we_store(p, sg, row, k, lane_pick(acc, tlm_lane()), n);
}
// the window's 8-bit copies, then 8 warps' staged part rows (E / 32 Q8_0 blocks each)
static inline size_t hc_down_smem(int W, int E) { return (size_t) W * (E / 32) * sizeof(A8g) + (size_t) 8 * ((E / 32 * 34 + 15) / 16 * 16); }

// ---- Q8_0 window product, rows staged through shared memory: k_wgemv_epi<Q8_0>'s arithmetic, bit for bit (same lane
// to unit mapping, same dq_dot order, same reduction and epilogue), but each warp reads its row with 16-byte coalesced
// loads (a Q8_0 block is 34 bytes, so the plain path reads it as 17 two-byte loads a lane), the next row's loads issued
// before the current row is summed. Whole rows (parts 1), rows 16-byte aligned, at most kQ8sMaxRow bytes.
// Block 128 threads; dynamic shared memory 4 x the row bytes rounded up to 16; grid: any (grid-stride over rows).
constexpr int kQ8sVec = 9;                                      // 16-byte loads a lane a row
constexpr int kQ8sMaxRow = 32 * 16 * kQ8sVec;                   // 4,608 bytes: rows of up to 4,336 numbers
static __device__ __forceinline__ const WSeg & q8s_seg(const WgemvEpiArgs & p, int & row) {
    int si = 0;
    while (si + 1 < p.nseg && row >= p.s[si].rows) { row -= p.s[si].rows; ++si; }
    return p.s[si];
}
static __device__ __forceinline__ void q8s_load(const WgemvEpiArgs & p, int it, int lane, int nv, int4 (&v)[kQ8sVec]) {
    const WSeg & sg = q8s_seg(p, it);
    const int4 * src = (const int4 *) (sg.w + (int64_t) it * sg.row_bytes);
#pragma unroll
    for (int j = 0; j < kQ8sVec; ++j) {
        const int q = lane + 32 * j;
        if (q < nv) { const int4 t = src[q]; v[j].x = t.x; v[j].y = t.y; v[j].z = t.z; v[j].w = t.w; }
    }
}
__global__ void __launch_bounds__(128) k_wgemv_q8s(const WgemvEpiArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = win_n(p.n_dev);
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS;
    const int U = p.k / 32;                                     // units (blocks) a row
    const int rb = U * 34, nv = (rb + 15) / 16, ws = nv * 16;
    uint8_t * sm = (uint8_t *) smem + (size_t) wid * ws;
    int rows = 0;
    for (int i = 0; i < p.nseg; ++i) rows += p.s[i].rows;
    const int stride = (int) gridDim.x * ((int) blockDim.x / TLM_WS);
    int item = (int) blockIdx.x * ((int) blockDim.x / TLM_WS) + wid;
    int4 v[kQ8sVec];
#pragma unroll
    for (int j = 0; j < kQ8sVec; ++j) { v[j].x = 0; v[j].y = 0; v[j].z = 0; v[j].w = 0; }
    if (item < rows) q8s_load(p, item, lane, nv, v);
    while (item < rows) {
#pragma unroll
        for (int j = 0; j < kQ8sVec; ++j) {
            const int q = lane + 32 * j;
            if (q < nv) { int4 * d = (int4 *) sm + q; d->x = v[j].x; d->y = v[j].y; d->z = v[j].z; d->w = v[j].w; }
        }
        tlm_warp_barrier();
        const int next = item + stride;
        if (next < rows) q8s_load(p, next, lane, nv, v);
        float acc[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        for (int u = lane; u < U; u += TLM_WS) {
            const uint8_t * blk = sm + (size_t) u * 34;
            const Dq w0 = W<T_Q8_0>::dq(blk, 0, 0, Tabs{nullptr});
            const Dq w1 = W<T_Q8_0>::dq(blk, 0, 1, Tabs{nullptr});
#pragma unroll
            for (int c = 0; c < kWinMax; ++c) {
                if (c < n) {
                    const A8g & a = p.x[(size_t) c * p.x_stride + u];
                    acc[c] = dq_dot<false>(w0, a, 0, acc[c]);
                    acc[c] = dq_dot<false>(w1, a, 1, acc[c]);
                }
            }
        }
        wreduce<TLM_WS>(acc, n);
        int r = item;
        const WSeg & sg = q8s_seg(p, r);
        we_store(p, sg, r, 0, lane_pick(acc, lane), n);
        tlm_warp_barrier();
        item = next;
    }
}

// ---- k_hc_mix with a block per (32 positions, copy k) instead of per 32 positions (4x the blocks: the plain kernel runs
// only E / 32 = 64 blocks on a 170-SM card). Each block: the down parts' silu as 8-bit blocks (as k_hc_mix), its 32 up
// rows of copy k, sigmoid x xn into vpart[c][k][e]; the last of the HC blocks of a position group sums the copies in
// k_hc_mix's order ((v0 + v1) + (v2 + v3)), scales, and writes h and hq. Bit-identical to k_hc_mix.
// Grid (E / 32, HC); 256 threads; dynamic shared memory hc_mix_smem(T, rank). cnt: [E / 32] zero before and after.
template <int T>
__global__ void __launch_bounds__(256) k_hc_mix4(const HcMixArgs p, float * vpart, int * cnt) {
    static_assert(GridOf<T>::v < 0, "k_hc_mix4 reads formats without code books");
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED int last;
    A8g * zq = (A8g *) smem;                                    // [kWinMax][rank / 32]
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = win_n(p.n_dev);
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int rb = p.rank / 32, k = (int) blockIdx.y, bx = (int) blockIdx.x;
    TLM_SHARED float xs4[kWinMax][32];                          // this block's xn (32 positions of copy k, the window)
    for (int i = (int) threadIdx.x; i < n * 32; i += (int) blockDim.x)
        xs4[i / 32][i % 32] = p.xn[(size_t) (i / 32) * p.xn_stride + (size_t) k * p.E + bx * 32 + i % 32];
    for (int i = wid; i < n * rb; i += nw) {
        const int c = i / rb, b = i % rb;
        float z = 0.0f;
        for (int q = 0; q < p.parts; ++q) z += p.sd[((size_t) c * p.parts + q) * p.sd_stride + 32 * b + lane];
        a8_put(zq + c * rb + b, k_silu(z));
    }
    if (p.injf && bx == 0 && k == 0 && (int) threadIdx.x < n * p.HC) {
        const int c = (int) threadIdx.x / p.HC, kk = (int) threadIdx.x % p.HC;
        float z = 0.0f;
        for (int q = 0; q < p.parts; ++q) z += p.inj[((size_t) c * p.parts + q) * p.inj_stride + kk];
        p.injf[(size_t) c * p.injf_stride + kk] = 2.0f * k_sigm(z);
    }
    __syncthreads();
    // 8 lanes a row: warp w, lane group g -> position el = 4 w + g of this group, copy k
    const int g = lane / 8, sub = lane % 8, el = wid * 4 + g, e = bx * 32 + el;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c * rb;
    float acc[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
    WLane<T, 8>::run(p.up + ((int64_t) k * p.E + e) * p.up_row_bytes, 0, rb, sub, n, zq, coff, Tabs{nullptr}, acc);
    wreduce<8>(acc, n);
#pragma unroll
    for (int c = 0; c < kWinMax; ++c)
        if (c < n && sub == 0)
            vpart[((size_t) c * p.HC + k) * p.E + e] = k_sigm(acc[c] * p.up_scale) * xs4[c][el];
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        last = atomicAdd(cnt + bx, 1) == p.HC - 1;
        if (last) cnt[bx] = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const volatile float * vp = vpart;
    for (int c = wid; c < n; c += nw) {
        const int ee = bx * 32 + lane;
        float v[4];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) v[kk] = kk < p.HC ? vp[((size_t) c * p.HC + kk) * p.E + ee] : 0.0f;
        const float h = ((v[0] + v[1]) + (v[2] + v[3])) * p.s;
        p.h[(size_t) c * p.h_stride + ee] = h;
        a8_put(p.hq + (size_t) c * p.hq_stride + bx, h);
    }
}

static inline size_t hc_fused_smem(int rank) { return (size_t) kWinMax * (rank / 32) * sizeof(A8g); }

} // namespace q4x
} // namespace tlm
