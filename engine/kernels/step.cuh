// tierlm engine, kernel library: the step's own numbers and inputs, shared by every family (wave 7, kernel gaps 1).
//
//   Step            the window's numbers in device memory, the shape every family wrote for itself (qwen35's q35::Step,
//                   qwen4exp's q4x::Step: the same first fields). The library's kernels read &st->n (window width),
//                   st->pos (each token's cell), &st->n_keep (the commits' kept count); st->one is a column of 1.0 for
//                   epilogues that want a multiplier vector.
//   k_step_args     the core's StepArgs (int32 n_tok, int64 pos0, int32 undo) and an optional kept count into a Step
//   k_step_keep     after the accept step on the card: n_keep = *n_keep + add, undo = 0
//   k_step_next     chained guesses: every position moves on by d
//   k_embed_rows    the stream X [c][HC copies][E] starts as the token's embedding row (any GGUF format quant.h decodes,
//                   times a scale), read on the card by token id, or copied from floats the host made; optionally a
//                   second plain copy [c][E] (an MTP block's embedding input)
//   k_a8_cols       n columns of floats into 8-bit activation blocks (A8g): the products' input
//
// Every kernel reads the window width from device memory (1..kWinMax). CUDA, HIP and the host emulator from one source.
#pragma once
#include "kcommon.cuh"

namespace tlm {

struct Step {
    int n;                  // tokens in the window (1..kWinMax)
    int pos0;               // position of the first
    int undo;               // 1: an undoable check: the conversation state is left alone until the commit
    int n_keep;             // commits: tokens kept (in a window: undo ? 0 : n)
    int pos[kWinMax];       // pos0 + c (one conversation: cell = position)
    float one[kWinMax];     // 1.0 for every column
};

static __device__ __forceinline__ int step_width(const Step * s) { return win_n(&s->n); }

// One thread. n_keep: a kept count on the card (an accept step's report), or null (a window: undo ? 0 : n).
__global__ void k_step_args(Step * st, const int32_t * n_tok, const int64_t * pos0, const int32_t * undo, const int32_t * n_keep) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = *n_tok < 1 ? 1 : *n_tok > kWinMax ? kWinMax : *n_tok;
    st->n = n;
    st->pos0 = (int) *pos0;
    st->undo = undo ? *undo : 0;
    st->n_keep = n_keep ? *n_keep : (st->undo ? 0 : n);
    for (int c = 0; c < kWinMax; ++c) { st->pos[c] = st->pos0 + c; st->one[c] = 1.0f; }
}

// After the accept step on the card: the commits advance the state by the kept count (+ add: the anchor, for families
// whose report counts guesses only). One thread.
__global__ void k_step_keep(Step * st, const int32_t * n_keep, int add) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    st->n_keep = *n_keep + add;
    st->undo = 0;
}

// Between chained guesses: positions move on by d. One thread.
__global__ void k_step_next(Step * st, int d) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    st->pos0 += d;
    for (int c = 0; c < kWinMax; ++c) st->pos[c] += d;
}

struct EmbedRowsArgs {
    float * X; int64_t X_stride;    // [c][HC][E]: column c at X + c * X_stride (HC * E when packed)
    int HC;                         // copies of the row (1: a plain stream)
    float * Y; int64_t Y_stride;    // optional second copy [c][E], or null
    const float * rows;             // [c][E] floats made on the host, or null:
    const int32_t * tok;            // token ids (column c: tok[c])
    const uint8_t * table; int type; int64_t row_bytes; int blk, bbytes;   // the embedding tensor (glue: embed_rows_args)
    int vocab;                      // > 0: ids outside [0, vocab) give a zero row (no read past the table)
    float scale;                    // 1, or e.g. sqrt(E) (Gemma)
    int E;
    const int * n_dev;
};
// Grid ((E + 255) / 256, nmax), 256 threads: a thread a number.
__global__ void __launch_bounds__(256) k_embed_rows(const EmbedRowsArgs p) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int c = (int) blockIdx.y;
    if (c >= win_n(p.n_dev)) return;
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= p.E) return;
    float v;
    if (p.rows) v = p.rows[(int64_t) c * p.E + i];
    else {
        const int id = p.tok[c];
        if (p.vocab > 0 && (id < 0 || id >= p.vocab)) v = 0.0f;
        else v = deq(p.type, p.table + (int64_t) id * p.row_bytes + (int64_t) (i / p.blk) * p.bbytes, i % p.blk) * p.scale;
    }
    float * x = p.X + (int64_t) c * p.X_stride + i;
    for (int k = 0; k < p.HC; ++k) x[(int64_t) k * p.E] = v;
    if (p.Y) p.Y[(int64_t) c * p.Y_stride + i] = v;
}

// n columns of k floats into 8-bit blocks (column c at x + c * xs, out + c * os blocks). A warp a block of 32; any grid
// (grid-stride), 128 threads. Equal to wdot.cuh's a8_store / kcommon's a8_put.
__global__ void __launch_bounds__(128) k_a8_cols(const float * x, int xs, int k, A8g * out, int os, const int * n_dev) {
    tlm_pdl_wait();
    tlm_pdl_trigger();
    const int n = win_n(n_dev), per = k / 32;
    const int lane = tlm_lane();
    const int warp = (int) ((blockIdx.x * blockDim.x + threadIdx.x) / TLM_WS), warps = (int) (gridDim.x * blockDim.x / TLM_WS);
    for (int i = warp; i < n * per; i += warps) {
        const int c = i / per, b = i % per;
        a8_put(out + (int64_t) c * os + b, x[(int64_t) c * xs + 32 * b + lane]);
    }
}

} // namespace tlm
