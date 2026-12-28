// tierlm engine contracts: the RAM-expert mailbox, shared by GPU kernels and the CPU worker (the app's
// too). Plain C layout: compiled by nvcc, hipcc and the host compiler alike; no pointers inside, so the
// same bytes mean the same thing from either side.
//
// Owner: compartment 7 (RAM experts). The family's MoE step (compartments 4, 9) calls the kernel library's post/wait
// kernels with a Mailbox* from ExpertBank::mailbox (core.h); it never touches the worker.
//
// One step of one MoE layer:
//   GPU  post: writes x [x_dim, n_tok] f32, ids [n_used, n_tok] i32, w [n_used, n_tok] f32 into the arrays, then
//        bumps `posted` (after a system-scope fence)
//   CPU  worker: sees posted, computes the picks whose experts live in RAM (slot_of[e] < 0), writes their weighted sum
//        to out [out_dim, n_tok], sets done = posted
//   GPU  goes on with the VRAM experts meanwhile; wait: spins until done == posted (or sets `failed` after a bound),
//        then adds out into its result
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
namespace tlm {
#endif

struct Mailbox {
    volatile uint32_t posted;       // written by the GPU after the arrays
    uint32_t pad0[15];
    volatile uint32_t done;         // written by the CPU after `out`
    volatile uint32_t failed;       // set by the GPU's wait when it stopped waiting (the worker never answered)
    uint32_t pad1[14];
    int32_t n_tok;                  // written by post
    int32_t n_used, x_dim, out_dim, max_tok;   // fixed when the core makes the mailbox
    int32_t pad2[11];              // ([0], [1]: the card's own times of the last answer, k_mbx_combine's `tm`)
};

// Array offsets from the mailbox's start, each 256-byte aligned (the app's offsets).
static inline size_t mb_align(size_t n) { return (n + 255) & ~(size_t)255; }
static inline size_t mb_ids_off(int n_used, int max_tok) { (void)n_used; (void)max_tok; return 256; }
static inline size_t mb_w_off(int n_used, int max_tok) { return 256 + mb_align((size_t)n_used * max_tok * 4); }
static inline size_t mb_x_off(int n_used, int max_tok) { return mb_w_off(n_used, max_tok) + mb_align((size_t)n_used * max_tok * 4); }
static inline size_t mb_out_off(int n_used, int max_tok, int x_dim) { return mb_x_off(n_used, max_tok) + mb_align((size_t)x_dim * max_tok * 4); }
static inline size_t mb_size(int n_used, int max_tok, int x_dim, int out_dim) {
    return mb_out_off(n_used, max_tok, x_dim) + mb_align((size_t)out_dim * max_tok * 4);
}

#ifdef __cplusplus
static_assert(sizeof(Mailbox) <= 256, "the header fits before the arrays (192 bytes)");
} // namespace tlm
#endif
