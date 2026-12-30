# Two kernels for Qwen4's replies: DeltaNet's middle and the experts' plan. RTX 5080 PC, Dec 29, 2026

Claude's measurements, not confirmed by Chad. Standalone tests with made-up numbers in Qwen4-35B-A3B's shape. **Nothing is in the engine yet**, no model was loaded, no 5090, no AMD card.

| ms a check on the RTX 5080, all layers | 2 words | 3 | 4 | 6 | 8 | 16 |
|---|---|---|---|---|---|---|
| DeltaNet's middle (30 layers), now | 0.291 | 0.354 | 0.401 | 0.569 | 0.666 | 1.198 |
| `k_gdn_one` | 0.188 | 0.201 | 0.217 | 0.244 | 0.270 | 0.377 |
| The router with its plan (40 layers), now | 0.310 | 0.363 | 0.382 | 0.469 | 0.521 | 0.900 |
| the router with `router_plan_fast` | 0.267 | 0.297 | 0.297 | 0.351 | 0.363 | 0.590 |
| **Less, both** | **0.15** | **0.22** | **0.27** | **0.44** | **0.55** | **1.13** |

Medians (seed 11 to 14 for DeltaNet, 12 for the router); 10 to 90% of the runs lie within 0.005 ms, in the router's first start within 0.025. Every run: `gdn-runs.txt` (4 starts of 40 rounds), `plan-runs.txt` (2 starts of 60). Both write the same bits as the kernels they replace.
**What the 5090 will gain is an estimate:** about the same, since both waited for steps in a row and not for the card's width. 0.2 to 0.5 ms of a check by its width.

## 1. DeltaNet's middle: `engine/kernels/gdn_mid.cuh`, `k_gdn_one`
**The plan's premise was partly wrong.** In a check the middle was one launch a layer already: the convolution is done by the input product, and the memory is advanced for all layers by one launch at the end. There were no launches to merge. The time was inside `k_gdn`:
- four blocks a value head met through a counter in card memory before the norm could start. Now a block is a whole head and the outputs stay in shared memory;
- every row's sum took 5 exchanges between lanes, 40 for a warp's 8 rows, twice a word. Taken together: 9, the same pairs added, so the same bits.

**Undo.** The kernel writes the output blocks and nothing else: not the memory, not the convolution's state, not its inputs. A refused word has left nothing to take back. `k_gdn_commit_all` replays the kept words afterwards, as it does now, with `TIERLM_Q4X_COMMIT_ASYNC` or without.

**Right?** `engine/kernels/tests/gdnmid_gpu.bat`, shared memory poisoned: widths 1 to 16, kept counts 0, 1, half, all but one, all, in both layouts the engine has (148 cases a start): outputs, memory and convolution state the same to the last bit; the memory also the same as the old kernels leave when only the kept words are run, one at a time; chains of 60 checks the same.
Against double precision both are off by the same 1.0 to 1.1e-7 in the memory. Three things broken on purpose are noticed.

**Tried and dropped:**
- State in place, the memory written by the same launch. Only a plain step (one word, always kept) can do that: 0.318 ms against 0.308 for today's two launches; with the convolution apart 0.362 (`run2-in-place.txt`; the first version 0.335, `run1-first-design.txt`). **So plain steps keep today's kernels.**
- A commit from stored deltas, without dot products: 0.153 against 0.154 to 0.157 ms at up to 8 words. It waits for the card's memory (`run1-first-design.txt`).
- The old kernel's switches: `TIERLM_Q4X_GDN=1` or `2` with `GROUP=4` give at most 0.04 ms.

The commit is 0.15 ms here (the memory's 60 MB read and written). Off the critical path is the only way to win it: `TIERLM_Q4X_COMMIT_ASYNC`.

## 2. The study: the plan by the router's launch, the shared expert on a side stream
**What runs today, model all in VRAM:** the router's last block already writes the plan (`router_plan` in `k_router_x`), and the shared expert is already more items in the experts' own two launches (`wexp_pipe.cuh`; `mx`). Read from the code: neither is a launch of its own. So the 0.5 to 1.2 ms estimated for this row were mostly not there.

**A side stream for the shared expert: no.** `study_gpu.cu`, stand-in kernels that read as many bytes as the real ones, 40 layers in one graph, ms:

| Experts a layer (about 1, 4, 8 words) | Shared among the experts, as now | On a side stream | No shared expert at all | Only an empty kernel on the side |
|---|---|---|---|---|
| 8 | 0.905 | 0.934 | 0.752 | 0.793 |
| 23 | 2.060 | 2.086 | 1.913 | 1.947 |
| 43 | 3.605 | 3.634 | 3.446 | 3.492 |

Slower by about 0.03 ms at every width. The two edges a layer cost 0.03 to 0.05 ms, and the shared expert waits for the card's memory, which the experts use too. If its work were free, all of it is 0.15 ms here.

**The plan itself: yes, but not as a new launch.** As a launch of its own, 0.22 ms for 40 layers at 8 words (0.05 at one word); inside the router 0.20 (0.521 with, 0.324 without). `5080-2026-12-28-replies` had estimated 0.07. Each pick walked the list one pick at a time, up to three times.
`engine/kernels/router_plan.cuh`, `router_plan_fast`: a pick compares itself with 32 picks at once and works out its group, its place and its entry from counted bits. Inside the router the plan now costs 0.04.
`engine/kernels/tests/plan_gpu.bat`: 896 cases (1 to 24 picks a word, 1 to 16 words, blocks of 128 and 256 threads, picks marked -1 and -2) and 96 inside the router, all the same int for int; 112 of 112 changed picks noticed. The first version held its masks in registers (158 to 255, with spills): rewritten before it was timed. Now the router needs no more than before (127 on RTX 50).

**Experts in RAM or on the SSD:** a layer split between VRAM and RAM makes no plan (`use_plan` is off there: its picks become places only in `k_mbx_post`), so nothing changes for it, and nothing is gained. Its shared expert runs in launches of its own, before the wait for the processor's experts.
**Seen on the way, for small cards, not measured:** without a plan the pipelined expert kernels (`k_xp_*`) never run in a split layer. `router_plan_fast` in `k_mbx_post` after `sel_v` is written would give them one, but they don't yet read experts brought over by the card (`cap2`), and what they do with a pick of -1 has to be checked first.

## Compiled
Both files, and the router with the new plan: sm_75, 86, 89, 120 without spills, and with ROCm's own clang for the 11 AMD targets (`compile.txt`, `cards.bat`, `amd.bat`). Run only on the RTX 5080.

## Not proven
- The gain in a real check: the engine's graph, real neighbours, the 5090. Here the launches around the middle are stand-ins.
- RTX 20, 30, 40 and AMD: compiled, not run. There no launch starts early, so the gain may differ.
- `k_gdn_one` with other head counts than 16 and 32 (the code takes any; memories of 128 only), and windows of several conversations: those stay with `k_gdn_sh`.
- What the made-up picks say about real ones: the new plan's time doesn't depend on them, the old one's does a little.
