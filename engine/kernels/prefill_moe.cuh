// tierlm engine, kernel library: routed experts for a prompt, grouped by expert (compartment 5; the prompt-sized
// counterpart of experts.cuh's K11 / K12).
//
//   k_moe_count   per expert: how many of the prompt's (token, pick) pairs name it
//   k_moe_fill    per expert: its packed positions (experts in id order, each expert's pairs in (token, pick) order),
//                 the token of every packed position, the packed position of every pair, and the expert's column tiles
//                 for the grouped product (expert, first position, columns <= BN); block 0 also writes the tile count
//   gemm.cuh      gate / up: one grouped product (input columns gathered by token, output at packed positions, each
//                 expert's NVFP4 scale in the epilogue); then k_moe_swiglu -> 8-bit act at packed positions; down: one
//                 grouped product over the packed act
//   k_moe_combine per token, in pick order: sum_j w[c][j] yd[pos(c, j)] + g_c ysh[c] (the shared expert, run as a plain
//                 product over all tokens, with sigmoid gate g_c or 1), added to the hyper-connection copies or stored
//
// Every step is deterministic: positions come from ordered scans (no atomics), each output is one fixed sequence of
// operations, and the combine order is the pick order, the decode kernels' order (experts.cuh exp_down_finish).
#pragma once
#include "gemm.cuh"

namespace tlm {

struct MoePlan {
    int * cnt;                  // [E] pairs an expert
    int * pos_tok;              // [n * topk] token of each packed position
    int * inv;                  // [n * topk] packed position of pair (c, j) = c * topk + j
    int * t_exp, * t_p0, * t_n; // [max tiles] the grouped product's tiles
    int * ntiles;               // [1]
};
// most tiles a plan can have for n tokens: every expert's partial tile plus the full ones
static inline int moe_max_tiles(int n, int topk, int E, int bn) { return (n * topk + bn - 1) / bn + E; }

// Grid E; 256 threads.
__global__ void __launch_bounds__(256) k_moe_count(const int * sel, int npairs, int * cnt) {
    TLM_SHARED float scratch[32];
    tlm_pdl_wait();
    const int e = (int) blockIdx.x;
    int m = 0;
    for (int i = (int) threadIdx.x; i < npairs; i += (int) blockDim.x) m += sel[i] == e;
    const float s = block_sum((float) m, scratch);            // (exact: counts below 2^24)
    if (threadIdx.x == 0) cnt[e] = (int) s;
    tlm_pdl_trigger();
}

// Grid E; 256 threads.
template <int BN>
__global__ void __launch_bounds__(256) k_moe_fill(const int * sel, int npairs, int topk, int E, MoePlan p) {
    TLM_SHARED int chunk_n[256];
    TLM_SHARED int s_off, s_tb, s_tot;
    tlm_pdl_wait();
    const int e = (int) blockIdx.x, tid = (int) threadIdx.x, nt = (int) blockDim.x;
    if (tid == 0) {
        int off = 0, tb = 0, tot = 0;
        for (int f = 0; f < E; ++f) {
            const int c = p.cnt[f], t = (c + BN - 1) / BN;
            if (f < e) { off += c; tb += t; }
            tot += t;
        }
        s_off = off; s_tb = tb; s_tot = tot;
    }
    // ordered compaction: thread tid scans pairs [i0, i1), counts, exclusive prefix over threads in order, writes
    const int per = (npairs + nt - 1) / nt, i0 = tid * per, i1 = i0 + per < npairs ? i0 + per : npairs;
    int m = 0;
    for (int i = i0; i < i1; ++i) m += sel[i] == e;
    chunk_n[tid] = m;
    __syncthreads();
    if (tid == 0) { int s = 0; for (int i = 0; i < nt; ++i) { const int v = chunk_n[i]; chunk_n[i] = s; s += v; } }
    __syncthreads();
    int at = s_off + chunk_n[tid];
    for (int i = i0; i < i1; ++i)
        if (sel[i] == e) { p.pos_tok[at] = i / topk; p.inv[i] = at; ++at; }
    const int c = p.cnt[e];
    for (int t = tid; t * BN < c; t += nt) {
        p.t_exp[s_tb + t] = e; p.t_p0[s_tb + t] = s_off + t * BN; p.t_n[t + s_tb] = c - t * BN < BN ? c - t * BN : BN;
    }
    if (e == 0 && tid == 0) *p.ntiles = s_tot;
    tlm_pdl_trigger();
}

// act[j][F / 32] = 8-bit silu(g) * u for packed rows j < rows; g = gu[j][f], u = gu[j][F + f] (the products already
// carry the expert scales). Grid (ceil(F / 32 / 8), rows = n * topk); 256 threads, a warp a block.
__global__ void __launch_bounds__(256) k_moe_swiglu(const float * gu, int64_t gu_stride, int F, A8g * act, int64_t act_stride) {
    tlm_pdl_wait();
    const int j = (int) blockIdx.y, b = (int) blockIdx.x * 8 + (int) threadIdx.x / TLM_WS;
    if (b < F / 32) {
        const float * r = gu + (size_t) j * gu_stride;
        const int f = 32 * b + tlm_lane();
        a8_put(act + (size_t) j * act_stride + b, k_silu(r[f]) * r[F + f]);
    }
    tlm_pdl_trigger();
}

struct MoeCombArgs {
    const float * yd; int64_t yd_stride;            // down outputs at packed positions [n * topk][E]
    const int * inv; const float * wsel;            // [n][topk]
    const float * ysh; int64_t ysh_stride;          // shared expert's down output [n][E], or null
    const float * sg;                               // [n] its raw gate, or null (weight 1)
    float * X; int64_t X_stride; const float * inj; int inj_stride; int HC;     // add into the copies, or
    float * y; int64_t y_stride;                                                // (X null) store
    int E, topk;
};
// Grid (ceil(E / 256), n); 256 threads.
__global__ void __launch_bounds__(256) k_moe_combine(const MoeCombArgs p) {
    tlm_pdl_wait();
    const int c = (int) blockIdx.y, r = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (r < p.E) {
        float s = 0.0f;
        for (int j = 0; j < p.topk; ++j)
            s = tlm_fma(p.wsel[(size_t) c * p.topk + j], p.yd[(size_t) p.inv[(size_t) c * p.topk + j] * p.yd_stride + r], s);
        if (p.ysh) {
            const float g = p.sg ? k_sigm(p.sg[c]) : 1.0f;
            s = tlm_fma(g, p.ysh[(size_t) c * p.ysh_stride + r], s);
        }
        if (p.X)
            for (int k = 0; k < p.HC; ++k) p.X[(size_t) c * p.X_stride + (size_t) k * p.E + r] += s * p.inj[(size_t) c * p.inj_stride + k];
        else p.y[(size_t) c * p.y_stride + r] = s;
    }
    tlm_pdl_trigger();
}

} // namespace tlm
