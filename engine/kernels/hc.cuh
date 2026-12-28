// tierlm engine, kernel library tier P: the hyper-connection stream mixer's two halves for a window of tokens
// (KERNEL_LIST K3; the reference maths is src/model/build.cpp hc_norm / hc_read, the token engine's k_hcnorm / k_hcmix2).
//
// The residual stream of a token is HC copies of the width E (X: [HC][E] floats per token). Before each block:
//
//   1. k_hc_norm: every copy RMS-normed on its own, times w [HC * E]:  xn = X / sqrt(mean(X^2) + eps) * w,
//      as floats and as 8-bit blocks (the input of the down/inject product, a WE_PART product in wgemv_epi.cuh:
//      [HC * E -> rank + HC], scale 1/HC unless the norm weights hold it, each row in `parts` split-K parts).
//   2. k_hc_mix: z = silu(sum of the down parts) as 8-bit blocks (rank numbers); per width position e and copy k,
//      g = sigmoid(up[k E + e] . z); h[e] = s * sum_k g * xn[k E + e]  (s = 1/HC, or 1 when pre-scaled); h as floats and
//      8-bit blocks (the block's input). With inject: each copy's share inj[k] = 2 sigmoid(sum of the inject parts),
//      which the block's output product adds back with (WE_INJECT, or the experts' combine).
//
// k_hc_mix reads the up weights once for all the window's tokens: a block takes 32 positions e (one 8-bit block of h
// per token), a warp 4 of them; the HC rows of one e are read by 4 groups of 8 lanes at once (a 256-number row is 8 units).
#pragma once
#include "kcommon.cuh"

namespace tlm {

struct HcNormArgs {
    const float * X; int64_t X_stride;      // token c's copies at X + c * X_stride: [HC][E]
    const float * w;                        // [HC * E]
    float * xn; int64_t xn_stride;          // [HC * E] per token
    A8g * xq; int64_t xq_stride;            // [HC * E / 32] per token
    int E, HC;
    float eps;
    const int * n_dev;
};

// Grid (HC, kWinMax): block (copy k, token c); 256 threads, E a multiple of 256.
__global__ void __launch_bounds__(256) k_hc_norm(const HcNormArgs p) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.n_dev);
    const int k = (int) blockIdx.x, c = (int) blockIdx.y;
    if (c >= n) return;
    const float * x = p.X + (size_t) c * p.X_stride + (size_t) k * p.E;
    float ss = 0.0f;
    for (int i = (int) threadIdx.x; i < p.E; i += (int) blockDim.x) ss = tlm_fma(x[i], x[i], ss);
    ss = block_sum(ss, scratch);
    const float r = k_rsqrt(ss / (float) p.E + p.eps);
    for (int i = (int) threadIdx.x; i < p.E; i += (int) blockDim.x) {
        const size_t j = (size_t) k * p.E + i;
        const float v = x[i] * r * p.w[j];
        p.xn[(size_t) c * p.xn_stride + j] = v;
        a8_put(p.xq + (size_t) c * p.xq_stride + j / 32, v);            // 32 consecutive i a warp
    }
    tlm_pdl_trigger();
}

// One stream (HC = 1): the same numbers from a block of 1,024 threads that reads each once and holds it, E up to 1,024 PER. The norm's weights are read
// before the wait: they don't change. The square sum adds up in another order, so the last bits differ from k_hc_norm's. Grid kWinMax
template <int PER>
__global__ void __launch_bounds__(1024) k_norm_wide(const HcNormArgs p) {
    TLM_SHARED float scratch[32];
    const int tid = (int) threadIdx.x, c = (int) blockIdx.x;
    float w[PER], x[PER], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < PER; ++j) { const int i = 1024 * j + tid; w[j] = i < p.E ? p.w[i] : 0.0f; }
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early, as k_hc_norm)
    if (c >= win_n(p.n_dev)) return;
    const float * in = p.X + (size_t) c * p.X_stride;
#pragma unroll
    for (int j = 0; j < PER; ++j) { const int i = 1024 * j + tid; x[j] = i < p.E ? in[i] : 0.0f; }
#pragma unroll
    for (int j = 0; j < PER; ++j) ss = tlm_fma(x[j], x[j], ss);
    const float r = k_rsqrt(block_sum(ss, scratch) / (float) p.E + p.eps);
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = 1024 * j + tid;
        if (i >= p.E) continue;                     // (E a multiple of 32: a warp is all in or all out)
        const float v = x[j] * r * w[j];
        p.xn[(size_t) c * p.xn_stride + i] = v;
        a8_put(p.xq + (size_t) c * p.xq_stride + i / 32, v);
    }
    tlm_pdl_trigger();
}

struct HcMixArgs {
    const uint8_t * up; int64_t up_row_bytes;   // [HC * E rows][rank]: row k * E + e
    float up_scale;                             // tensor scale of the up weights (NVFP4), 1 otherwise
    const float * sd; int sd_stride;            // down parts: token c, part q at sd + (c * parts + q) * sd_stride: [rank]
    const float * inj; int inj_stride;          // inject parts (or null): (c * parts + q) * inj_stride: [HC]
    int parts;
    const float * xn; int64_t xn_stride;        // k_hc_norm's floats
    float * h; int64_t h_stride;                // [E] per token
    A8g * hq; int64_t hq_stride;                // [E / 32] per token
    float * injf; int injf_stride;              // [HC] per token: 2 sigmoid(inject), or null
    int E, HC, rank;
    float s;                                    // 1/HC, or 1 when the norm weights hold it
    const int * n_dev;
};

constexpr int kHcMax = 4;                       // copies the mixer kernel takes (Qwen4: 4)
constexpr int kRankMax = 512;

// the mixer's per-position epilogue for token columns [C0, C1) (kcommon.cuh's groups; columns >= n read column 0 and
// store nothing): g = sigmoid(up . z) times the copy, summed over the copies, (0+1)+(2+3)
template <int C0, int C1>
static __device__ __forceinline__ void hc_cols(const HcMixArgs & p, const float * acc, int n, int k, int e, int el, int lane, float (*hs)[32],
                                                const float (*xs)[kHcMax][32]) {
#pragma unroll
    for (int c = C0; c < C1; ++c) {
        const int cc = c < n ? c : 0;
        float v = k < p.HC ? k_sigm(acc[c] * p.up_scale) * xs[cc][k][el] : 0.0f;   // (the block's staged xn)
        (void) e;
        v += tlm_shfl_xor(v, 8);
        v += tlm_shfl_xor(v, 16);
        if (lane == 0 && c < n) hs[c][el] = v * p.s;
    }
}
#define TLM_HC_COLS(c0, c1, _) hc_cols<c0, c1>(p, acc, n, k, e, el, lane, hs, xs)

// Grid E / 32 blocks; 256 threads. Dynamic shared memory: hc_mix_smem(type, rank).
template <int T>
__global__ void __launch_bounds__(256) k_hc_mix(const HcMixArgs p) {
    TLM_DYN_SMEM(uint32_t, smem);
    TLM_SHARED float hs[kWinMax][32];
    const Tabs t = tabs_setup<T>(smem);
    A8g * zq = (A8g *) (smem + ((tabs_words(GridOf<T>::v) + 3) & ~3));   // [kWinMax][rank / 32]
    tlm_pdl_wait();
    tlm_pdl_trigger();                              // (early: the next launch is scheduled now; it waits for this one to finish)
    const int n = win_n(p.n_dev);
    const int lane = tlm_lane(), wid = (int) threadIdx.x / TLM_WS, nw = (int) blockDim.x / TLM_WS;
    const int rb = p.rank / 32;
    // this block's xn (32 positions x HC copies x the window) staged first: its loads overlap the z work below, and the
    // gated mean then reads shared memory instead of waiting on a global load a token
    TLM_SHARED float xs[kWinMax][kHcMax][32];
    for (int i = (int) threadIdx.x; i < n * p.HC * 32; i += (int) blockDim.x) {
        const int c = i / (p.HC * 32), k = (i / 32) % p.HC, el = i % 32;
        xs[c][k][el] = p.xn[(size_t) c * p.xn_stride + (size_t) k * p.E + blockIdx.x * 32 + el];
    }
    // z for every token: silu of the down parts' sum (parts added in order), as 8-bit blocks
    for (int i = wid; i < n * rb; i += nw) {
        const int c = i / rb, b = i % rb;
        float z = 0.0f;
        for (int q = 0; q < p.parts; ++q) z += p.sd[((size_t) c * p.parts + q) * p.sd_stride + 32 * b + lane];
        a8_put(zq + c * rb + b, k_silu(z));
    }
    if (p.injf && blockIdx.x == 0 && (int) threadIdx.x < n * p.HC) {
        const int c = (int) threadIdx.x / p.HC, k = (int) threadIdx.x % p.HC;
        float z = 0.0f;
        for (int q = 0; q < p.parts; ++q) z += p.inj[((size_t) c * p.parts + q) * p.inj_stride + k];
        p.injf[(size_t) c * p.injf_stride + k] = 2.0f * k_sigm(z);
    }
    __syncthreads();
    // a group of 8 lanes a copy (k = lane / 8 < HC), 4 positions e a warp
    const int k = lane / 8, sub = lane % 8;
    int coff[kWinMax];
#pragma unroll
    for (int c = 0; c < kWinMax; ++c) coff[c] = c * rb;
    for (int i = 0; i < 32 / nw; ++i) {
        const int el = wid * (32 / nw) + i, e = (int) blockIdx.x * 32 + el;
        float acc[kWinMax];
#pragma unroll
        for (int c = 0; c < kWinMax; ++c) acc[c] = 0.0f;
        if (k < p.HC) WLane<T, 8>::run(p.up + ((int64_t) k * p.E + e) * p.up_row_bytes, 0, rb, sub, n, zq, coff, t, acc);
        wreduce<8>(acc, n);
        TLM_WGROUPS(n, TLM_HC_COLS, 0);                                   // (columns in branch-free groups)
    }
    __syncthreads();
    for (int c = wid; c < n; c += nw) {
        const float v = hs[c][lane];
        p.h[(size_t) c * p.h_stride + blockIdx.x * 32 + lane] = v;
        a8_put(p.hq + (size_t) c * p.hq_stride + blockIdx.x, v);
    }
    tlm_pdl_trigger();
}
static inline size_t hc_mix_smem(int t, int rank) {
    return ((wgemv_smem(t) + 15) & ~(size_t) 15) + (size_t) kWinMax * (rank / 32) * sizeof(A8g);
}

} // namespace tlm
