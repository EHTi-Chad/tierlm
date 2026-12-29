# Part 3 of prefill-teams: sparse attention and the n-gram step in the prompt reader (Dec 28 to 29, 5080 PC)

Everything here is a **standalone kernel test** on the RTX 5080: Qwen4-35B-A3B's shape (width 2,048, 16 query heads and 2 key heads of 256,
indexer 4 x 128, blocks of 4 cells, 512 blocks kept, context 131,072), **made-up numbers**, f16 context memory, a piece of 4,096 tokens
that starts at POS0. No model was loaded, the engine was not built or run, nothing was timed as whole-prompt tok/s. "A layer" is one of
the model's 10 attention layers; the gate row runs in all 40 layers.

Test: `engine/kernels/tests/attn2_gpu.cu` and `.bat`; `run.sh` / `run2.sh` here build it, take the card lock and run it. Raw output:
the `*.out` and `*.run.txt` files here (copied from `C:\dev\referee\attn2`).

## What is faster and right (measured)

| What | Now | New | How it was shown right |
|---|---|---|---|
| **The choice** (`k_pf_qsa_select`), launched with 256 threads a token instead of 1,024 (the kernel is unchanged: it already takes any count from 256) | 0.31 / 0.65 / 0.78 ms a layer at POS0 0 / 4,096 / 12,288 | **0.05 / 0.12 / 0.20** | every token's list the same to the last number, output memory filled with 0xff before |
| the same at depth: POS0 61,440 / 122,880 | 1.52 / 2.62 | 512 threads 1.24 / 2.69; 256 threads 1.40 / 4.35 (slower) | the same lists |
| **The indexer's products** ("attention in"): the router's f16 tensor-core product `k_gemm_h16` for all 640 rows at once, the input rounded to f16 first | 2.12 ms a layer (float `k_pf_router` + sum, twice) | **0.21** (rounding included) | against exact sums in doubles: old 1.8e-7, new 2.1e-4 (f16 rounding; the router has run this way since Dec 28) |
| **The gate row**: new kernel `k_pf_row1` (`engine/kernels/prefill_row1.cuh`), a warp a token | 0.145 ms a layer, 40 layers | **0.011** | against exact sums: old 1.8e-7, new 1.2e-7; output filled with 0xff before |
| **The attention core** `k_attn_u` with weights as 2^x by one instruction (`k_attn_u<256, KV_F16, 1>`; the default, 0, is unchanged) | 1.66 / 3.06 / 3.79 / 4.87 / 5.48 ms a layer at POS0 0 / 4,096 / 12,288 / 61,440 / 122,880 | **1.51 / 2.80 / 3.54 / 4.45 / 5.20** (5 to 9%) | against the old kernel's output, all 4,096 tokens: 0.00006 to 0.00016 (the old kernel is 0.0062 from the exact sums: 8-bit output) |

Worth, for a 4,096-token piece (10 attention layers, 40 gate rows), **estimated from these standalone times, not run in the engine**:
choice about 5 ms (piece 2 and later; 2.6 in the first), indexer products about 9 of the engine's 9.85 (the engine's own timer shows 1.0 ms
a layer for them where this test shows 2.1: not explained, so the gain may be nearer 8), gate row about 5.4 of 6, attention core about 2.5.
Together about 20 ms of the 5080's roughly 530 ms a piece (4%); on a 5090 the share is larger, since the experts there cost 64 ms, not 209.

## What was tried and is NOT faster (measured)

- **A new attention core, `k_attn_p` (`engine/kernels/attn_u2.cuh`): right, but 20 to 40% slower.** 512 threads a block, two warps a token,
  the 8 heads as columns of the tensor-core product, 128 registers a thread instead of 251 (so 16 warps on a core, not 8).
  First version: 2.32 / 3.81 / 4.53 ms against 1.66 / 3.08 / 3.82. As exact as the old one (0.00625 / 0.00626 / 0.00606 from the exact
  sums, both). Taken apart (POS0 4,096; old kernel 3.08): without loads 3.16, without any product or exponential 2.49, bare skeleton 1.0
  to 1.6. So its products and exponentials cost about 1.3 ms, its loads 0.65, and the rest, the stage barriers and bookkeeping of 16 warps,
  is as large as the old kernel's whole load path. Second try (block lists read a stage ahead, 2^x): **slower still, 2.65 / 4.36 / 4.99**;
  a version reading two stages ahead was wrong (0.0075, worst token 0.09) and was taken out. Two tries failed: stopped. The file stays,
  compiles, and nothing calls it. Do not integrate it.
- `k_attn_u` with the rescale left out when no score rose (X = 2): no gain (1.66 against 1.66, 3.04 against 3.06), and with 2^x together
  (X = 3) the gain of 2^x is lost (register count rises to 253 to 254). Use X = 1 alone.
- A larger score memory (64 MB instead of the engine's 2 MB, so one launch instead of 2 to 8): no gain up to POS0 12,288 (scores 0.05 / 0.17 /
  0.37 against 0.05 / 0.18 / 0.41; choice the same). **At depth a small gain** (256 MB, 1 or 2 launches instead of 32 or 64; `t4-score256.txt`):
  POS0 61,440 scores 1.59 against 1.81 and choice 1.19 against 1.51; POS0 122,880 scores 2.84 against 2.95 and choice 2.04 against 2.57.
  It costs VRAM that experts could use, so only worth it where the card has room.

## Where the time goes (measured, old kernels alone, ms a layer; POS0 0 / 4,096 / 12,288 / 61,440 / 122,880)

| Kernel | ms |
|---|---|
| `k_pf_attn_prep` (norm, positions, f16 copies) | 0.27 at every depth |
| indexer q (`k_pf_qsa_q`), block keys | 0.03, 0.00 |
| scores (`k_pf_qsa_score`) | 0.05 / 0.18 / 0.41 / 1.81 / 2.89 (2 / 4 / 8 / 32 / 64 launches) |
| choice (`k_pf_qsa_select`, 1,024 threads) | 0.31 / 0.65 / 0.78 / 1.51 / 2.60 |
| union (`k_pf_qsa_union`) | 0.16 / 0.23 / 0.23 / 0.23 / 0.24 (479 / 991 / 1,299 / 1,741 / 1,908 blocks a tile of 8 tokens, rho 0.9) |
| attention (`k_attn_u`) | 1.66 / 3.06 / 3.79 / 4.87 / 5.48 |

These match the engine's own stage times for pieces 1, 2 and 4 of a real prompt (`C:\dev\referee\qsa\pf-prof.err`: choice 0.69 / 1.17 / 1.53,
union 0.155 / 0.22 / 0.22, attention 1.62 / 2.95 / 3.37 a layer), so the made-up lists are near a real prompt's.

Probes of `k_attn_u` (POS0 0 / 4,096 / 12,288): **without its loads 1.65 / 3.03 / 3.77** (the same as with them: it does not wait for memory);
**without its products 0.93 / 1.66 / 2.14** (loads, barriers and bookkeeping alone are half). Work done for tokens that don't want a block
(read from the joined lists): 9% / 25% / 34% more warp-stages than needed.

## Every run, in order

1. `old`: old kernels alone, three depths. Numbers above.
2. First probes: **invalid.** `-DPROBE=2` was cut at the `=` by cmd, so "no products" was really "no loads", and the no-load scores were
   rubbish, so the joined lists differed (401 against 479 blocks). Fixed: flags without `=`, probes read the plain run's lists (`uni_*.bin`).
3. `noload`, `nomath`: the probes above.
4. `regs`: compile only, register counts (`k_attn_u` 251, `k_attn_p` 128 with 32 to 40 bytes spilled).
5. `new`: `k_attn_p`, first version: right, slower.
6. `cuts` (three runs, POS0 4,096): `k_attn_p` with parts left out. One of them, with lists read two stages ahead: wrong answers, 4.72 ms.
7. `t3` (`SCORE_MB=64`): gate row, choice by thread count, score memory, `k_attn_p` second version (slower).
8. `idx`: indexer products.
9. `t4`: `k_attn_u` X = 1, 2, 3 and the choice at five depths.
10. `t4` again with `SCORE_MB=256` at POS0 61,440 and 122,880: `t4-score256.txt`.

## Not tested

The engine with any of it (not built, not run); a real model or prompt; whole-prompt tok/s; the 5090; RTX 20 to 40 and AMD (not compiled:
`check-cards.bat` not run; `k_pf_row1` is plain code, `au_exp`'s instruction is NVIDIA's and falls back to expf elsewhere); q8_0 context
memory; 128-wide heads; the choice between 16,384 and 61,440 tokens deep (which thread count wins there); the indexer products' f16
rounding judged by the lists it picks in a real model (only the products' own error is measured); replies (their kernels are untouched:
`k_attn_u`'s default and `k_pf_qsa_select` are the same code as before).
