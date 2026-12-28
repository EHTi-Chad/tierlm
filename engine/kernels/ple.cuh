// tierlm engine, kernel library: the n-gram embedding block (KERNEL_LIST K2, Qwen4's "PLE") and its commit
// (wave 7, kernel gaps 5). Moved here from engine/families/qwen4exp (k_ple / k_plecommit), same arithmetic, with the
// window's numbers read through plain device pointers instead of the family's Step.
//
// Per stream copy k (one block a copy) and token c, in order:
//   rk = rsqrt(mean(key_k^2) + eps), rq = rsqrt(mean(x_k^2) + eps)
//   dot = sum_e (key rk nk) (x rq nq) / sqrt(E);  gt = sigmoid(sign(dot) sqrt(max(|dot|, 1e-6)))
//   gv = val gt;  gvn = gv rsqrt(mean(gv^2) + eps) nc
//   X_k += gv + silu(sum_t seq[c + t DIL] conv[t])      seq = [SL kept inputs | the window's gvn], SL = (K - 1) DIL
// The kept inputs (state [SL][C], oldest first) advance by the window when not undoable; an undoable check leaves them
// and keeps each token's gvn in the journal g [c][C]; k_ple_commit then advances them by the kept count.
#pragma once
#include "kcommon.cuh"

namespace tlm {

constexpr int kPleSlMax = 32;                           // convolution history rows (K - 1) * DIL at most

struct PleArgs {
    float * X;                                          // [c][HC E] the stream copies
    const float * key;                                  // [c][HC E]
    const float * val;                                  // [c][E]
    const float * nk, * nq, * nc, * conv;               // [HC E] x3, [HC E][K]
    float * state;                                      // [SL][C], oldest first (C = HC E)
    float * g;                                          // journal [c][C]
    int E, HC, K, DIL;
    float eps;
    const int * n_dev;                                  // the window width
    const int * undo_dev;                               // 1: leave the state alone (journal only), or null (0)
};

// Grid HC (a block a copy), 1024 threads (any multiple of 32 up to 1024).
__global__ void __launch_bounds__(1024) k_ple(const PleArgs p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    TLM_SHARED float scratch[32];
    TLM_SHARED float gts[kWinMax], rgs[kWinMax];
    const int k = (int) blockIdx.x, n = win_n(p.n_dev);
    const int64_t C = (int64_t) p.HC * p.E, off = (int64_t) k * p.E;
    const int SL = (p.K - 1) * p.DIL;
    for (int c = 0; c < n; ++c) {
        const float * key = p.key + c * C, * x = p.X + c * C;
        float sk = 0.0f, sq = 0.0f;
        for (int e = (int) threadIdx.x; e < p.E; e += (int) blockDim.x) { const float a = key[off + e], b = x[off + e]; sk += a * a; sq += b * b; }
        sk = block_sum(sk, scratch);
        sq = block_sum(sq, scratch);
        const float rk = k_rsqrt(sk / p.E + p.eps), rq = k_rsqrt(sq / p.E + p.eps);
        float dot = 0.0f;
        for (int e = (int) threadIdx.x; e < p.E; e += (int) blockDim.x) dot += key[off + e] * rk * p.nk[off + e] * x[off + e] * rq * p.nq[off + e];
        dot = block_sum(dot, scratch) / k_sqrt((float) p.E);
        const float gt = k_sigm(dot < 0.0f ? -k_sqrt(k_fmax(fabsf(dot), 1e-6f)) : k_sqrt(k_fmax(fabsf(dot), 1e-6f)));
        float sg = 0.0f;
        for (int e = (int) threadIdx.x; e < p.E; e += (int) blockDim.x) { const float gv = p.val[(int64_t) c * p.E + e] * gt; sg += gv * gv; }
        sg = block_sum(sg, scratch);
        if (threadIdx.x == 0) { gts[c] = gt; rgs[c] = k_rsqrt(sg / p.E + p.eps); }
    }
    __syncthreads();
    const int undo = p.undo_dev ? *p.undo_dev : 0;
    for (int e = (int) threadIdx.x; e < p.E; e += (int) blockDim.x) {
        const int64_t ch = off + e;
        float seq[kPleSlMax + kWinMax];
        for (int r = 0; r < SL; ++r) seq[r] = p.state[(int64_t) r * C + ch];
        for (int c = 0; c < n; ++c) {
            const float gv = p.val[(int64_t) c * p.E + e] * gts[c];
            const float gvn = gv * rgs[c] * p.nc[ch];
            seq[SL + c] = gvn;
            p.g[c * C + ch] = gvn;
            float acc = 0.0f;
            for (int t = 0; t < p.K; ++t) acc += seq[c + t * p.DIL] * p.conv[ch * p.K + t];
            p.X[c * C + ch] += gv + k_silu(acc);
        }
        if (!undo) for (int r = 0; r < SL; ++r) p.state[(int64_t) r * C + ch] = seq[n + r];
    }
}

// After a check: the history advanced by the kept count (*keep_dev, 0..kWinMax). Grid C / 256, 256 threads.
__global__ void __launch_bounds__(256) k_ple_commit(float * state, const float * g, int C, int SL, const int * keep_dev) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int nk = *keep_dev > kWinMax ? kWinMax : *keep_dev;
    const int r = (int) (blockIdx.x * 256 + threadIdx.x);
    if (nk <= 0 || r >= C) return;
    float seq[kPleSlMax + kWinMax];
    for (int k = 0; k < SL; ++k) seq[k] = state[(int64_t) k * C + r];
    for (int t = 0; t < nk; ++t) seq[SL + t] = g[(int64_t) t * C + r];
    for (int k = 0; k < SL; ++k) state[(int64_t) k * C + r] = seq[nk + k];
}

} // namespace tlm
