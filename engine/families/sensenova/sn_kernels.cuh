// SenseNova-Loop (sensenova_loop): the kernels its step needs beside Qwen3.5's. The model is a dense Qwen3.5 whose middle layers run twice; the engine
// is handed every visit as a layer of its own (the weights shared, the memories not), so the loop needs no code here. What is new:
//
//   the streams      in the middle layers X2[c] is 2 copies of the width. Before attention and before the feed-forward part, 8 numbers m = w . rms(both
//                    copies together) + b give: how much of each copy goes in (pre, sigmoid), how much of the block's output each copy gets (post, 2
//                    sigmoid), and a 2 x 2 matrix the copies are mixed by, its rows, then its columns, made to add up to 1, `iters` times over.
//                    The step: k_sn_in works out w . X in pieces with the norm's sum beside it (the norm only scales the 8 sums, so it needs no pass of
//                    its own), k_sn_mix does all the rest: the matrix, the block's input with its RMS norm, and X2 mixed in place. The block's last
//                    product then adds post x its output to both copies (WE_INJECT with HC 2). Into the streams: no kernel, the first k_sn_in and
//                    k_sn_mix read the one stream twice. Out of them: k_sn_leave, the mean.
//   a prompt         k_sn_pf: all of it in one launch, two tokens a block, so a weight is loaded once for both; the block output before it is taken in
//                    on the way.
//
// CUDA, HIP and the host emulator from one source (kcommon.cuh). A token's numbers don't depend on the window's width.
#pragma once
#include "../../kernels/kcommon.cuh"

namespace tlm {
namespace sn {

constexpr int kMS = 2, kRows = 2 * kMS + kMS * kMS;        // copies; the router's numbers a token
constexpr int kSlice = 512;                                // numbers of X2 a k_sn_in block takes
constexpr int kPer = 16;                                   // widths to 4,096 at 256 threads

struct MixArgs {
    const float * x; int64_t x_stride; int two;            // copy s of token c at x + c x_stride + s two (into the streams: two = 0)
    float * X2; int E;                                     // [c][2][E], written mixed
    const float * w, * b; int rows;                        // [rows][2 E], [rows]: 8, or 4 (the copies are never mixed)
    const float * norm;                                    // the block's own norm [E]
    float pre_scale, eps; int iters;
    float * part;                                          // [c][2 E / kSlice][kRows + 1]
    float * h; A8g * hq; float * post;                     // [c][E], [c][E / 32], [c][2]
    const float * add, * add_inj; int add_one;             // a prompt: [c][E] still to be added to x, times add_inj [c][2] (add_one: whole)
    int N;                                                 // a prompt's tokens
    const int * n_dev;
};

// the 8 numbers of a token (m: normed sums and bias in) -> pre, post, and C[written][read]
static __device__ __forceinline__ void route(const float * m, int rows, int iters, float * pre, float * post, float (*C)[kMS]) {
    pre[0] = k_sigm(m[0]); pre[1] = k_sigm(m[1]);
    post[0] = 2.0f * k_sigm(m[2]); post[1] = 2.0f * k_sigm(m[3]);
    if (rows < kRows) { C[0][0] = C[1][1] = 1.0f; C[0][1] = C[1][0] = 0.0f; return; }
    const float a = k_fmax(m[4], m[5]), b = k_fmax(m[6], m[7]);
    float p = k_exp(m[4] - a), q = k_exp(m[5] - a), r = k_exp(m[6] - b), s = k_exp(m[7] - b);
    for (int i = 0; i < iters; ++i) {
        const float u = 1.0f / (p + q), v = 1.0f / (r + s);
        p *= u; q *= u; r *= v; s *= v;
        const float y = 1.0f / (p + r), z = 1.0f / (q + s);
        p *= y; r *= y; q *= z; s *= z;
    }
    C[0][0] = p; C[0][1] = q; C[1][0] = r; C[1][1] = s;
}

// Grid 2 E / kSlice; 256 threads
__global__ void __launch_bounds__(256) k_sn_in(const MixArgs p) {
    constexpr int PER = kSlice / 256;
    TLM_SHARED float red[kWinMax][kRows + 1][8];
    const int s = (int) blockIdx.x, S = (int) gridDim.x, tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / TLM_WS;
    const int k = s * kSlice / p.E, at = s * kSlice - k * p.E;             // (E a multiple of 512: a slice is one copy's)
    float w[kRows][PER];                                   // (weights: before the wait)
#pragma unroll
    for (int r = 0; r < kRows; ++r)
#pragma unroll
        for (int j = 0; j < PER; ++j) w[r][j] = r < p.rows ? p.w[(size_t) r * 2 * p.E + s * kSlice + 256 * j + tid] : 0.0f;
    tlm_pdl_wait();
    const int n = win_n(p.n_dev);
    for (int c = 0; c < n; ++c) {
        const float * x = p.x + (size_t) c * p.x_stride + (size_t) k * p.two + at + tid;
        float v[PER], ss = 0.0f;
#pragma unroll
        for (int j = 0; j < PER; ++j) { v[j] = x[256 * j]; ss = tlm_fma(v[j], v[j], ss); }
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            float a = 0.0f;
#pragma unroll
            for (int j = 0; j < PER; ++j) a = tlm_fma(w[r][j], v[j], a);
            a = tlm_warp_sum(a);
            if (lane == 0) red[c][r][warp] = a;
        }
        ss = tlm_warp_sum(ss);
        if (lane == 0) red[c][kRows][warp] = ss;
    }
    __syncthreads();
    for (int i = tid; i < n * (kRows + 1); i += 256) {
        const int c = i / (kRows + 1), r = i % (kRows + 1);
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) a += red[c][r][q];
        p.part[((size_t) c * S + s) * (kRows + 1) + r] = a;
    }
    tlm_pdl_trigger();
}

// Grid tokens; 256 threads. S: k_sn_in's grid. Every warp works out the token's few numbers for itself, a lane a sum
__global__ void __launch_bounds__(256) k_sn_mix(const MixArgs p, int S) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int c = (int) blockIdx.x, tid = (int) threadIdx.x, lane = tlm_lane(), per = p.E / 256;
    if (c >= win_n(p.n_dev)) return;
    float t = 0.0f;
    if (lane <= kRows) for (int s = 0; s < S; ++s) t += p.part[((size_t) c * S + s) * (kRows + 1) + lane];
    t *= k_rsqrt(tlm_shfl(t, kRows) / (float) (kMS * p.E) + 1e-6f);
    if (lane < p.rows) t += p.b[lane];
    float m[kRows], pre[kMS], post[kMS], C[kMS][kMS];
#pragma unroll
    for (int r = 0; r < kRows; ++r) m[r] = tlm_shfl(t, r);
    route(m, p.rows, p.iters, pre, post, C);
    if (tid < kMS) p.post[(size_t) c * kMS + tid] = post[tid];
    const float * x = p.x + (size_t) c * p.x_stride + tid;
    float * X = p.X2 + (size_t) c * kMS * p.E + tid;
    float o[kPer], ss = 0.0f;
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        o[i] = 0.0f;
        if (i >= per) continue;
        const float a = x[256 * i], b = x[(size_t) p.two + 256 * i];
        o[i] = (pre[0] * a + pre[1] * b) * p.pre_scale;
        ss = tlm_fma(o[i], o[i], ss);
        X[256 * i] = C[0][0] * a + C[0][1] * b;
        X[(size_t) p.E + 256 * i] = C[1][0] * a + C[1][1] * b;
    }
    const float f = k_rsqrt(block_sum(ss, scratch) / (float) p.E + p.eps);
#pragma unroll
    for (int i = 0; i < kPer; ++i) {
        if (i >= per) continue;
        const int at = 256 * i + tid;
        const float v = o[i] * f * p.norm[at];
        p.h[(size_t) c * p.E + at] = v;
        a8_put(p.hq + (size_t) c * (p.E / 32) + at / 32, v);
    }
    tlm_pdl_trigger();
}

// Out of the streams: X[c] = the copies' mean, with a prompt's last block output (add) taken in. Grid (ceil(E / 256), tokens); 256 threads
__global__ void __launch_bounds__(256) k_sn_leave(float * X, const float * X2, const float * add, const float * add_inj, int E, const int * n_dev) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, e = (int) (blockIdx.x * 256 + threadIdx.x);
    if (e < E && (!n_dev || c < win_n(n_dev))) {
        const float * x = X2 + (size_t) c * kMS * E + e;
        float a = x[0], b = x[E];
        if (add) { const float y = add[(size_t) c * E + e]; a += y * add_inj[(size_t) c * kMS]; b += y * add_inj[(size_t) c * kMS + 1]; }
        X[(size_t) c * E + e] = 0.5f * (a + b);
    }
    tlm_pdl_trigger();
}

// A prompt: the router and the block's input for tokens 2 b and 2 b + 1. Grid ceil(N / 2); 256 threads
constexpr int kPfTok = 2;
__global__ void __launch_bounds__(256) k_sn_pf(const MixArgs p) {
    TLM_SHARED float red[kPfTok][kRows + 1][8];
    TLM_SHARED float sums[kPfTok][kRows + 1];
    TLM_SHARED float nrm[kPfTok][8];
    tlm_pdl_wait();
    const int c0 = (int) blockIdx.x * kPfTok, tid = (int) threadIdx.x, lane = tlm_lane(), warp = tid / TLM_WS, per = p.E / 256;
    const int nt = p.N - c0 < kPfTok ? p.N - c0 : kPfTok;
    float x[kPfTok][kMS][kPer], acc[kPfTok][kRows + 1];
#pragma unroll
    for (int t = 0; t < kPfTok; ++t) {
        const bool in = t < nt;
        const size_t c = (size_t) (in ? c0 + t : c0);
        const float * q = p.x + c * p.x_stride + tid, * y = p.add ? p.add + c * p.E + tid : nullptr;
        float inj[kMS];
#pragma unroll
        for (int s = 0; s < kMS; ++s) inj[s] = !p.add || p.add_one ? 1.0f : p.add_inj[c * kMS + s];
#pragma unroll
        for (int r = 0; r <= kRows; ++r) acc[t][r] = 0.0f;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const float v = y && i < per ? y[256 * i] : 0.0f;
#pragma unroll
            for (int s = 0; s < kMS; ++s) {
                x[t][s][i] = i < per ? q[(size_t) s * p.two + 256 * i] + v * inj[s] : 0.0f;
                acc[t][kRows] = tlm_fma(x[t][s][i], x[t][s][i], acc[t][kRows]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        if (r >= p.rows) continue;
        const float * w = p.w + (size_t) r * 2 * p.E + tid;
#pragma unroll
        for (int s = 0; s < kMS; ++s)
#pragma unroll
            for (int i = 0; i < kPer; ++i) {
                if (i >= per) continue;
                const float g = w[(size_t) s * p.E + 256 * i];
#pragma unroll
                for (int t = 0; t < kPfTok; ++t) acc[t][r] = tlm_fma(g, x[t][s][i], acc[t][r]);
            }
    }
#pragma unroll
    for (int t = 0; t < kPfTok; ++t)
#pragma unroll
        for (int r = 0; r <= kRows; ++r) { const float a = tlm_warp_sum(acc[t][r]); if (lane == 0) red[t][r][warp] = a; }
    __syncthreads();
    if (tid < kPfTok * (kRows + 1)) {
        const int t = tid / (kRows + 1), r = tid % (kRows + 1);
        float a = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) a += red[t][r][q];
        sums[t][r] = a;
    }
    __syncthreads();
    float o[kPfTok][kPer];
#pragma unroll
    for (int t = 0; t < kPfTok; ++t) {
        float m[kRows], pre[kMS], post[kMS], C[kMS][kMS], ss = 0.0f;
        const float f = k_rsqrt(sums[t][kRows] / (float) (kMS * p.E) + 1e-6f);
#pragma unroll
        for (int r = 0; r < kRows; ++r) m[r] = r < p.rows ? sums[t][r] * f + p.b[r] : 0.0f;
        route(m, p.rows, p.iters, pre, post, C);
        if (t < nt && tid < kMS) p.post[(size_t) (c0 + t) * kMS + tid] = post[tid];
        float * X = p.X2 + (size_t) (c0 + t) * kMS * p.E + tid;
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            const float a = x[t][0][i], b = x[t][1][i];
            o[t][i] = (pre[0] * a + pre[1] * b) * p.pre_scale;
            ss = tlm_fma(o[t][i], o[t][i], ss);
            if (i >= per || t >= nt) continue;
            X[256 * i] = C[0][0] * a + C[0][1] * b;
            X[(size_t) p.E + 256 * i] = C[1][0] * a + C[1][1] * b;
        }
        ss = tlm_warp_sum(ss);
        if (lane == 0) nrm[t][warp] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < kPfTok; ++t) {
        if (t >= nt) continue;
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q) ss += nrm[t][q];
        const float f = k_rsqrt(ss / (float) p.E + p.eps);
#pragma unroll
        for (int i = 0; i < kPer; ++i) {
            if (i >= per) continue;
            const int at = 256 * i + tid;
            const float v = o[t][i] * f * p.norm[at];
            p.h[(size_t) (c0 + t) * p.E + at] = v;
            a8_put(p.hq + (size_t) (c0 + t) * (p.E / 32) + at / 32, v);
        }
    }
    tlm_pdl_trigger();
}

} // namespace sn
} // namespace tlm
