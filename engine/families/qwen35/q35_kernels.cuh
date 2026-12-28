// qwen35 family: the few kernels the step needs that engine/kernels has no shared version of yet (KERNELS_NEEDED.md
// lists them for the kernel library). Everything else is the library's (wgemv_epi, hc, router, experts, gdn, attn).
// On engine/kernels/kcommon.cuh: CUDA, HIP and the host emulator (kemu.h) from one source. Every kernel reads the
// window width (1..16) from device memory.
#pragma once
#include "../../kernels/kcommon.cuh"

namespace tlm {
namespace q35 {

constexpr int WMAX = 16;                                   // widest window (columns)

// The step's numbers in device memory. The library's kernels read &n (window width), pos (each token's cell) and
// &n_keep (the accepted count, for the commits).
struct Step {
    int n;          // tokens in the window (1..16)
    int pos0;       // position of the first
    int undo;       // 1: an undoable check: the conversation state is left alone until the commit
    int n_keep;     // commits: tokens kept (in a window: undo ? 0 : n)
    int pos[WMAX];  // pos0 + c (one conversation: cell = position)
    float one[WMAX];   // 1.0 for every column: the multiplier of the library's inject epilogue with one stream copy
};

static __device__ __forceinline__ int step_n(const Step * s) { const int n = s->n; return n < 1 ? 1 : n > WMAX ? WMAX : n; }

// The core's StepArgs (or the standalone host's Step fields) into the kernels' Step. One thread. n_keep: the kept count
// on the card (an accept), or null (a window: undo ? 0 : n).
__global__ void k_q35_args(Step * st, const int32_t * n_tok, const int64_t * pos0, const int32_t * undo, const int32_t * n_keep) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = *n_tok < 1 ? 1 : *n_tok > WMAX ? WMAX : *n_tok;
    st->n = n;
    st->pos0 = (int) *pos0;
    st->undo = undo ? *undo : 0;
    st->n_keep = n_keep ? *n_keep : (st->undo ? 0 : n);
    for (int c = 0; c < WMAX; ++c) { st->pos[c] = st->pos0 + c; st->one[c] = 1.0f; }
}

// The residual stream X [c][E] starts as the token's embedding row: read here from the table by token id (any format
// engine/quant.h decodes), or copied from floats the host made.
struct EmbedArgs {
    float * X;
    const float * rows;         // [c][E] floats, or null
    const int32_t * tok;        // token ids
    const uint8_t * table; int type; int64_t row_bytes; int blk, bbytes;
    float scale;
    int E;
    const Step * st;
};
__global__ void __launch_bounds__(256) k_q35_embed(const EmbedArgs p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y;
    if (c >= step_n(p.st)) return;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= p.E) return;
    float v;
    if (p.rows) v = p.rows[(int64_t) c * p.E + i];
    else {
        const uint8_t * row = p.table + (int64_t) p.tok[c] * p.row_bytes;
        v = deq(p.type, row + (int64_t) (i / p.blk) * p.bbytes, i % p.blk) * p.scale;
    }
    p.X[(int64_t) c * p.E + i] = v;
}

// A shared expert of another type than the routed ones (its products made apart): a = silu(gate) * up as 8-bit blocks.
// One warp a block of 32; grid-stride.
__global__ void __launch_bounds__(128) k_q35_swiglu_q(const float * g, const float * u, int F, A8g * out, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = step_n(st), per = F / 32;
    const int lane = tlm_lane(), warp = (int) ((blockIdx.x * blockDim.x + threadIdx.x) / TLM_WS), warps = (int) (gridDim.x * blockDim.x / TLM_WS);
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        const int64_t j = (int64_t) c * F + 32 * b + lane;
        a8_put(out + (int64_t) c * per + b, k_silu(g[j]) * u[j]);
    }
}

// The feed-forward block's output y [c][E] (the routed experts' sum, stored by k_exp_down), plus the apart shared expert
// sigmoid(sg[c]) * ysh[c] when there is one, written back to y (the trace point) and added to X.
__global__ void __launch_bounds__(256) k_q35_ffn_add(float * X, float * y, const float * ysh, const float * sg, int E, const Step * st) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y;
    if (c >= step_n(st)) return;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= E) return;
    const int64_t j = (int64_t) c * E + i;
    float s = y[j];
    if (ysh) { s = tlm_fma(sg ? k_sigm(sg[c]) : 1.0f, ysh[j], s); y[j] = s; }
    X[j] += s;
}

} // namespace q35
} // namespace tlm
