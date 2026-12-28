# RTX 5090, Dec 22 evening: Qwen3.8 Flash-Next on the new engine: steady on 12 of 13 texts

Unsloth's files: UD-IQ3_XXS (84 GB: 28.8 GB n-gram table, 50 GB of experts) and Q4_K_M (119 GB: 35.2 GB, 80 GB). `build-gate-cu12.9`,
f16 context memory, 8,192 context, one word at a time, no guessing, sampling not involved. 64 GB of RAM. The n-gram table stays on the
drive. **No speed was measured.** Text: `rebuild/referee/nemochonk/text.txt` (4,916 tokens). Data: `C:\dev\referee\qwen4-data\acc-fn-iq3`,
`acc-fn-q4`.

## What it took
- UD-IQ3_XXS was refused: layers 8, 10 and 13 keep their experts' down weights in Q2_0. The kernels had that type; the engine's list didn't.
- Q4_K_M needed nothing. It ran from VRAM, RAM and SSD: 13,893 of the 16,717 experts outside VRAM in a 50 GB pool, no failed step.
- Matrices kept as floats (DeltaNet's alpha and beta, the mixers' inject, the indexer) now get exact inputs, as on the old engine
  (`TIERLM_Q4X_FLOAT_IN=0`: 8-bit). It didn't cure what follows.

## UD-IQ3_XXS, one long text: perplexity
| VRAM limit | Old, 4,916 tokens | New, 4,916 | Old, first 2,048 | New, first 2,048 |
|---|---|---|---|---|
| none | 4.790 | 8.507 (8-bit inputs 6.637) | 4.95 | 9.79 (6.73) |
| 26 GB | | | 5.17 | 9.55 |
| 22 GB | 4.816 | 5.008 (8-bit inputs 5.449) | 4.91 | 5.51 (7.41) |
| 18 GB | | | 7.18 | 6.52 |

- The first 512 words agree in every run (KL 0.013 to 0.020, as Qwen4). After that a run can enter a worse stretch of about a thousand
  words and leave it again. The old engine did in 1 of 4 runs, the new one in most of its 6.
- The same settings twice give the same numbers, bit for bit.

## UD-IQ3_XXS, five fresh passages (`TIERLM_STEP_RESET=1024`, whole card, exact inputs)
| Passage | Words 1 to 512: old, new, KL | Words 513 to 1,024: old, new, KL |
|---|---|---|
| 1 | 11.06 11.20 0.016 | **5.00 8.11 0.237** |
| 2 | 2.14 2.13 0.004 | 2.31 2.34 0.015 |
| 3 | 12.17 12.26 0.019 | 6.39 6.37 0.019 |
| 4 | 8.56 8.53 0.020 | 4.36 4.36 0.023 |
| 5 | 3.34 3.36 0.017 | 2.77 2.82 0.013 (307 words) |

All: 4.973 old, 5.252 new. Nine of ten stretches match; one does not. The 8-bit run of this test was stopped (Chad needed the PC).

## UD-IQ3_XXS, twelve new texts, new engine only (9 PM)
The first 1,024 tokens of each, every one a new conversation; the old engine isn't run anymore (Chad). Texts: replies Qwen4 wrote (2 essays, 5 code)
and this repo's docs and code; `C:\dev\referee\qwen4-data\texts`, runs and scripts in `acc-fn-texts`.

| Text | Whole card: words 1 to 512, 513 to 1,024 | Limited to 22 GB | KL between them |
|---|---|---|---|
| C++ reply | 1.862 1.383 | 1.879 1.391 | 0.002 0.001 |
| C++ source | 4.488 3.654 | 4.523 3.716 | 0.027 0.018 |
| API docs | 4.376 3.325 | 4.355 3.360 | 0.012 0.015 |
| Architecture docs | 14.581 8.485 | 14.491 8.585 | 0.031 0.031 |
| Essay 1 | 3.642 3.029 | 3.646 3.041 | 0.005 0.003 |
| Essay 2 | 2.941 2.698 | 2.932 2.712 | 0.004 0.004 |
| HTML reply | 1.802 1.270 | 1.809 1.285 | 0.010 0.010 |
| JavaScript | 2.654 1.474 | 2.657 1.481 | 0.018 0.006 |
| C++ reply 2 | 1.381 1.033 | 1.381 1.035 | 0.001 0.001 |
| Python source | 4.043 1.362 | 4.010 1.362 | 0.018 0.005 |
| Python reply | 1.286 1.082 | 1.290 1.082 | 0.001 0.000 |
| C++ server source | 4.185 2.291 | 4.149 2.328 | 0.014 0.009 |
| **All** | **2.560** | **2.569** | |

No worse stretch in any: the two VRAM splits agree everywhere, and every second half scores better than its first. The worse stretches below and above
were all on one text (`nemochonk/text.txt`, this project's own handoff), which sends the old engine off track too. Not tested: conversations past
1,024 tokens on these texts.

## Q4_K_M, 3,000 words, whole card, one run each
| | Old | New |
|---|---|---|
| First 2,048 | 8.298 | 13.634 |
| After | 2.676 | 2.015 |
| All | 5.796 | 7.436 |

On the old engine this 4-bit file scores worse than the 3-bit one on the same first 2,048 words (8.30 against 4.95). Not explained.

## Looked for and not found
- The optional fast paths (all off: the same start of the error, 1,000 words). The attention's split (`TIERLM_Q4X_ATT_SPLIT=128`: the same).
- One wrong expert: every expert with 3 or more uses in 480 words also had words where its layer was nearly exact.
- A sudden wrong write into the DeltaNet memory at word 490, where layer 40's output starts to differ: the saved memories of both engines
  differ by 0.1 to 15% before and 0.1 to 26% after, in every layer.
- A constant bias: none in layers 0 to 15. Layers 18, 21 and 24 come out 0.5 to 0.7% larger. Not followed up.
- Layer by layer the engines differ as much on Qwen4's UD-IQ3_XXS, which scores the same on both.

## Test options added
`tierlm-logits --step` with `TIERLM_STEP_TOP`: `TIERLM_STEP_RESET=N` (a new conversation every N words), `TIERLM_SAVE_AT=p1,p2` with
`TIERLM_SAVE_DIR` (the conversation's memory to a file). `qwen4-acc.sh`: `oldbig`, `newbig`, `bigpool`. `qwen4-speed.sh`: `fn3`, `fn4`, `big` (not run yet).

`scripts\check-cards.bat`: NVIDIA sm_75, 86, 89, 120 ok; AMD's 11 targets and the whole app for gfx1201 ok. Compiled only.
