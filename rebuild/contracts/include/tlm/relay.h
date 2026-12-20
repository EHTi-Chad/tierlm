// tierlm engine contracts: the relay box, a hand-off between a recorded GPU step and a CPU worker, for the two kinds of
// CPU work besides RAM experts (Chad, Dec 19: kept, with tierlm's own CPU kernels, no ggml-cpu):
//   - whole layers in RAM: the card runs up to a run of RAM layers, hands the hidden state over, the CPU runs the run's
//     layers and hands the hidden state back (today: split mode "layers" on ggml-cpu);
//   - attention over context memory in RAM: the card computes q, k, v of an attention layer, the CPU writes k and v into
//     the RAM cache rows, attends over them and hands the result back (today: TIERLM_KV_RAM=1, model.cpp ~1821).
// Same protocol as the expert mailbox (mailbox.h), so one pair of post/wait kernels and one way of waiting serve all
// three. Plain C layout, no pointers inside: nvcc, hipcc and the host compiler read the same bytes.
//
// Owner: compartment 1 (this layout), kernels (post/wait) in 3, the worker side in 7 (engine/cpu).
//
// One hand-off:
//   GPU  post: writes the in array, then the header fields of this step (n_tok, pos0, kv_rows, seq) read from StepArgs,
//        then a system-scope fence, then bumps `posted`
//   CPU  worker: sees posted != done, does the job the box was made for (fixed at load: kind, layers, recipe), writes
//        `out`, sets done = posted
//   GPU  wait: spins until done == posted; past a bound it sets `failed` and the step reports an error (never wrong
//        numbers in silence). Unlike the expert mailbox nothing runs on the card meanwhile: the next kernels need `out`.
// Numbers that change per step are written by the post kernel from device memory, so the post/wait pair records into a
// captured graph like any kernel.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
namespace tlm {
#endif

enum RelayKind {
    RELAY_LAYERS = 1,               // in: hidden state [width, n_tok] f32; out: the same after layers [layer_lo, layer_hi)
    RELAY_ATTN = 2,                 // in: q, k, v of the new rows [q_width + 2 * kv_width, n_tok] f32; out: [o_width, n_tok]
};

struct RelayBox {
    volatile uint32_t posted;       // written by the GPU after the in array and the step fields
    uint32_t pad0[15];
    volatile uint32_t done;         // written by the CPU after `out`
    volatile uint32_t failed;       // set by the GPU's wait when it stopped waiting
    uint32_t pad1[14];
    // fixed when the core makes the box
    int32_t kind;                   // RelayKind
    int32_t layer_lo, layer_hi;     // RELAY_LAYERS: the run of RAM layers; RELAY_ATTN: layer_lo = the layer, hi = lo + 1
    int32_t pass;                   // looped models: which pass of a loop layer (its own cache)
    int32_t in_width, out_width;    // f32 numbers a row
    int32_t max_tok;                // rows the arrays hold; longer steps (prompt chunks) are posted in pieces of max_tok
    int32_t pad2;
    // written by the post kernel each step (from StepArgs)
    int32_t seq, n_tok;
    int64_t pos0;                   // position of the first row
    int64_t kv_rows;                // rows attention covers after this step's rows are written
    int32_t pad3[8];
};

static inline size_t rl_align(size_t n) { return (n + 255) & ~(size_t)255; }
static inline size_t rl_in_off(void) { return 256; }
static inline size_t rl_out_off(int in_width, int max_tok) { return 256 + rl_align((size_t)in_width * max_tok * 4); }
static inline size_t rl_size(int in_width, int out_width, int max_tok) {
    return rl_out_off(in_width, max_tok) + rl_align((size_t)out_width * max_tok * 4);
}

#ifdef __cplusplus
static_assert(sizeof(RelayBox) <= 256, "the header fits before the arrays");
} // namespace tlm
#endif
