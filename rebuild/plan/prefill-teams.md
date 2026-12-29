# Prompts as fast as Basalt: the work split over several agents (Chad, Dec 28, 2026, late)

Chad: a different model with more thinking, several agents, every part of the engine that has to be faster, each gain proven, in good time. "This is just not doing it this way anymore": no more one kernel at a time for 5%.
**Target:** Basalt on his 5090: 28,929 tok/s at 8,239 tokens, 20,813 at about 50,000. Ours there: 13,600 to 14,600 at 65,300.

## Where the time goes
5080, Qwen4 NVFP4, 128K, f16, a piece of 4,096 tokens, timer on, whole-number kernel off (`rebuild/results/5080-2026-12-28-prefill/stages.txt`), ms. The experts (209) are mostly copies from RAM here; on the 5090 they were 64 of 250.

| Part | ms | What reading Basalt's path showed (`C:\dev\referee\basalt-src\src\src\models\qwen4exp\prefill`; learn, don't copy) |
|---|---|---|
| Mixers: norm 30, down 25, z 4, up and gate 30 | 89 | Its streams are BF16, ours floats. `k_pf_hc_norm1` already adds the last output, norms and quantizes in one pass, but reads and writes 21.5 GB of streams a piece: 24 ms at 900 GB/s (worked out), so memory is its likely limit. As BF16: 12. Basalt sizes a slice so streams, 8-bit rows and weights stay in 85% of the L2 cache (`hc_slice_tokens`), works out the inject rows inside the norm kernel, and runs silu + quantize, then up + gate on whole numbers |
| DeltaNet: in 46, conv 11, prep 24, scan 20, norm 6 | 107 | `TIERLM_Q4X_PREFILL_I8=1`: in 28. Prep, conv and scan not yet compared with `gdn.cpp` |
| Products out 21, q k v 12 | 33 | with the switch: 13 and 7 |
| Attention: in 10, choice 15, union 2, core 34 | 61 | not yet compared with `qsa.cpp` |
| Experts' plan 9, shared expert 11, its sum 15 | 35 | the sum is made inside the next mixer's read (`hc_read_kernel`, COMB), never written to memory; experts' outputs are BF16 rows |
| Router 5, gate row 6, n-gram 10 | 21 | not yet compared |

Not proven: that memory is what holds the norm back, and any gain above. First test for each part: its kernel without loads, and without arithmetic.

## The split (each part: its own kernel file and its own test of the kernel alone, right and timed, before it goes in the engine)
1. **Mixers and streams as BF16** (`prefill_hc.cuh`; every user of `Xp`: norm, gate, `k_pf_inject`, n-gram gate and conv, embedding, `pf_front`, the last mixer). Largest, and the shared expert's sum belongs to it.
2. **DeltaNet** (`prefill_gdn.cuh`, `gdn_tc.cuh`): prep, conv, scan, norm.
3. **Attention** (sparse choice, core, inputs) and the n-gram step.
4. **Experts:** gate, up, SwiGLU and down in one (`TIERLM_Q4X_PREFILL_FUSE=1`, native 4-bit), plan, router. Its gain shows on the 5090 only.
5. **Dense products:** `gemm_i8.cuh` right with the other families, then on by default.
6. **Independent checker:** reads each part's code and repeats its numbers; is not told what the others think.

**Rules that keep it honest:** one agent at a time puts its part into `q4x_engine.cu`; one job at a time on the card (two timings at once are worth nothing), and no model load beside a big compile (31 GB of RAM). Each part has a switch and a line in the log that proves it ran.
Proof for each: `acc.sh` and `pair.py` at 118 lengths against `step.txt`, `base.sh` at 4,096 and 16,384 tokens off and on (both in the results folder above), hidden codes in the server, `check-cards.bat nvidia` and `amd`. The 5090 needs Chad's word.
