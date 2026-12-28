# Why the engine branch circled

Agent C, 2026-12-19. From `git log origin/main..origin/engine` (61 commits, all Dec 18-19) and the ggml fork's log
between 837d75c6 and 16cc67d8 (the token engine's 25 commits). Times are the commits' own (R).

## The main reason

The tuning happened on a path Y1 never ran. The token engine (tlm-engine.cu) takes only plain one-token steps: one
conversation, nothing to undo, no hidden state, every weight on one card, 16-bit KV (R: model_engine.cpp). Y1 guesses,
so every check and every step whose hidden state feeds MTP or DFlash went to ggml's graph. One case was found late
(226b304: prompt lookup asked for hidden states it didn't need, so the server never used the engine). Meanwhile the
measurements were the engine's own ms-a-word profile, not yardstick runs, and ENGINE_PLAN's numbers (176 tok/s, 5.45 ms)
were taken before the engine existed. **Build the window (check) path first and measure on the yardsticks.**

## What was tried and undone

| Tried | Undone | Why (as recorded) | Lesson |
|---|---|---|---|
| tq8: own Q8_0 product from the file layout, f32 activations, no quantize (c8862750, 06b37af7) | made opt-in (837d75c6) | "measured no faster than mmvq on the RTX 5090" | the big products were already at 1.3-1.5 TB/s; the time was in the small steps between them |
| Mixer norm inside the down products (c610f8e1) | 20a629e7 | each block re-quantized all 8,192 inputs | don't fuse a whole-vector prologue into a consumer with many blocks unless it is computed once and handed on |
| Expert gate/up: 8 rows a block (20a629e7), 4 warps a row (67899097) | back to 32-row blocks (19af9ab6) | "the other layouts measured slower" | at one token the 32-row block (one q8 block out per CTA) was best; measure layouts per window width |
| L2 prefetch of the next layer's small weights on a third stream (19af9ab6) | removed (7459d03a) | 3.79 vs 3.70 ms a word, slower | extra traffic competes for the same DRAM; overlap latency (PDL) instead. Basalt prefetches only after a read finishes, which is different and untested here |
| Split-K mixer sums with atomics (1489222a) | parts summed in order (7459d03a) | the same prompt gave different numbers run to run | keep every sum in a fixed order; greedy output must not change with drafting |
| Router picks experts in its last block (19f12b23) | own kernel again (16ef3d2d) | "fused: slower" | a serial tail inside a many-block kernel stalls it |
| Copies' inject shares summed in every block's epilogue | made once by hcmix (16ef3d2d) | serial loads: out products 4.5 -> 10 us | small per-block extra reads are not free in 5-us kernels |
| Experts picked inside the gate/up kernel, router rows in 4 parts (a9c4dfef) | reverted (3b90cbb8) | 3.23-3.33 vs 3.06-3.19 ms a word, and further from the CPU reference | same as the router tail; also check accuracy before speed |

Kept: q8_1 input cache (dcf00a7), bf16_q8 (120 -> 176 tok/s, measured), one-pass hcmix (f6c2e2b9), PDL on sm_90+
(71b3b5e9), the PLE state read into registers (it had been a 30 us chain of loads), the shared expert on a side stream (19f12b23, not
separately measured), context memory that grows and VRAM lent to experts (both "not measured yet").

## Rules for the rebuild

1. Every change is measured on a yardstick (Y1/Y2 first), with its switch, before the next one.
2. Window widths 1-16 from the start; a kernel that only does one token is not done.
3. Fixed summation order everywhere; compare against the reference before timing.
4. Don't fuse serial tails (top-k, whole-vector norms) into wide kernels; hand them on through a small launch or a
   counter.
5. Don't add DRAM traffic to hide latency.
