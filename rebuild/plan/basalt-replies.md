# Writing a reply: Basalt against tierlm (Dec 27, 2026, read from code; nothing timed)

Basalt `4e57c77`, tierlm `5631098`, by a helper of Claude's; not checked line by line. Every gain is an estimate. Q = `engine/families/qwen4exp/q4x_engine.cu`; B = Basalt's `src/models/qwen4exp/`.
Case: Qwen4 NVFP4, DFlash 2, 5090, 256K, f16. Chad's numbers: `rebuild/results/5090-2026-12-27-basalt`.

**In code most of the gap is the check itself.** Basalt's two runs fit 4.6 ms a round + 0.41 a guess; ours (Dec 22) 4.4 ms at one word, about 0.7 a further word, 1.3 for the guess: about 9.0 ms at Basalt's 4.65 guesses against its 6.5.

| # | Basalt | Ours | Expected |
|---|---|---|---|
| 1 | Guesses drawn at 0.4 x the temperature, the same chances used in the keep test (`B/serve/solo.cpp:179-192, 355`) | Drawn at 1 (`k_dfl_walk`, `q4x_dflash.cuh:542-612`) | +0.2 to 0.4 words a check in prose, less in code |
| 2 | Expert plan written by the router's launch, shared expert on a side stream, fewer launches in a row (`B/decode/verify/record_moe.cpp`, `record_layer.cpp:438-487`) | Separate combine (`Q:1266`) | 0.5 to 1.2 ms, the least certain |
| 3 | DeltaNet's middle one kernel, state in place (`record_layer.cpp:170-289`) | Separate launches; our fused one is off (`Q:614`) | 0.3 to 0.7 ms, another design needed |
| 4 | Commit on its own stream (`commit.cpp:285-315`) | In the check's graph (`Q:1301`); the async one is off, it crashed DFlash checks (`Q:384`) | 0.1 to 0.3 ms |
| 5 | The drafter's context update starts beside the head (`solo.cpp:226-237`) | After the check is accepted (`Q:2142-2180`) | 0.2 to 0.3 ms |
| 6 | Never rests; learns the cost of each width (`src/spec/draft_policy.cpp`) | Rests 32 to 512 plain steps after a losing round (`src/speculate.cpp:716-739`) | 0.1 to 0.3 words in prose |
| 7 | Head screened, exact rows for the top candidates only | All rows (`Q:1295`) | 0.1 to 0.2 ms |
| 8 | Draft head about 25K rows, top 16 in one launch | 32,768 rows, two launches (`Q:2070-2100`) | 0.1 to 0.2 ms |
| 9 | Lookup by words per ms, drafter skipped on a long match | Only if it starts with the drafter's guesses (`src/speculate.cpp:496`) | repetitive code only |

**#1 first; test it before changing anything:** the essay by API with `TIERLM_SPEC_DIST=<file> TIERLM_Q4X_CARD_SAMPLING=0`; from the lists, the mean sum of min(p, q) with q at 1 and sharpened to 0.4, first guess of each check. Higher at 0.4: divide the scores by 0.4 x T in `k_dfl_walk` for the draw and for the q returned. Exact, since the keep test holds for any q that is the one drawn from. The width rule keeps the best candidate's share at 1, decided before the drawn word is looked at.
**7.5 against 10.5 ms:** probably mostly not outside the check: 6 words wide costs about 9.2 by our own table; about 1.3 ms is unexplained. Test: the `human` prompt, one build, by API and from his page, `TIERLM_Q4X_GAPS=1 TIERLM_DRAFT_COST_LOG=1`, compared at equal width.
**Don't copy, they bend the output:** `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` (off there by default).
**Then:** 4 and 5, then 2 and 3. Together 1.1 to 2.5 ms: Basalt's 6.5 only at the top end.
