# RTX 5090, Dec 22 afternoon: Qwen4's IQ1 to IQ3 files on the new engine

Qwen4's routed experts take IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, on the card and in RAM; a Q8_0 shared expert rides
in the same launches. Off: `TIERLM_Q4X_IQ=0`. Two files, Qwen4-35B-A3B: Unsloth's UD-IQ3_XXS (experts IQ3_XXS, IQ3_S, IQ4_XS, Q4_K) and
ISTA-DASLab's GSQ-RCO IQ3_S (experts IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S). No file here has IQ1_S. f16 context memory.
`build-gate-cu12.9`. Through the API, not in Chad's chat page.

## Accuracy: 4,916 tokens, one at a time, no guessing (`rebuild/referee/qwen4-acc.sh`)

"16": the card limited to 15.3 GB, the rest of the experts in RAM. KL and "same first word" are against the old engine.

| File | Setup | Perplexity | Right first word | KL, first 2,048 / after | Same first word |
|---|---|---|---|---|---|
| UD-IQ3_XXS | old | 2.819 | 74.9% | | |
| | new | 2.833 | 75.0% | 0.0095 / 0.0085 | 96.1 / 97.1% |
| | new, 16 | 2.826 | 74.9% | 0.0094 / 0.0091 | 95.4 / 97.0% |
| IQ3_S | old | 2.874 | 74.9% | | |
| | new | 2.866 | 75.1% | 0.0136 / 0.0127 | 95.5 / 96.2% |
| | new, 16 | 2.877 | 75.1% | 0.0136 / 0.0134 | 95.4 / 96.1% |

The CPU worker refused and cancelled no window. Guessing (several words a check, other kernels): at temperature 0 the replies with DFlash 2
and without are the same letter for letter, 3 prompts of 200 tokens a file, all on the card.

## Speed: DFlash 2, guesses 4 adaptive to 7, cost rule on, T 1, top-k 20, top-p .95, min-p .05, batch 1024, replies of 2,048 tokens

Every run in the order run. Code is human, nico, castle, python, human, python; the essay came fifth. Nothing else ran on the PC except
light text editing during the first setup of IQ3_S.

| File, setup | Code, tok/s | Average | Essay | ms a check, code |
|---|---|---|---|---|
| UD-IQ3_XXS, on the card, 256K | 426 442 360 533 482 531 | **462** | 256 | 7.3 to 8.6 |
| the same, old engine | 357 402 302 378 359 361 | 360 | 196 | 10.2 to 10.8 |
| UD-IQ3_XXS, 15.3 GB, 64K, experts in RAM | 344 371 300 388 403 432 | **373** | 215 | 9.8 to 11.5 |
| IQ3_S, on the card, 256K | 463 547 440 559 564 532 | **517** | 266 | 7.8 to 8.4 |
| the same, old engine | 321 336 304 353 340 376 | 338 | 200 | 10.0 to 11.2 |
| IQ3_S, 15.3 GB, 64K, experts in RAM | 304 362 275 343 343 442 | **345** | 208 | 7.9 to 9.6 |
| NVFP4 again, on the card, 256K (509, essay 286 before the change) | 425 519 441 544 495 558 | **497** | 263 | 7.2 to 7.7 |

NVFP4's time a check is the same as before the change (6.9 to 7.7 ms); the averages differ by the words kept.

No old-engine speed with the card limited: with DFlash and experts in RAM the old engine stops on an illegal memory access after the
prompt. The Dec 21 server does it too, so it is older than this change; with guessing off it runs. Chad, Dec 22: the old engine is a dead end,
left as it is.

NVFP4 had 2.7 GB of the card free here, 7.2 GB earlier the same day: once the PC has learned experts for a file, the context memory no
longer starts small and grows (`!live` in `src/model/load.cpp`, read from the code, not tested apart), so all 6 GB of a 256K context is taken at load.

## Compiles for every card (`scripts\check-cards.bat`)

NVIDIA sm_75, 86, 89, 120: ok. AMD gfx1010, 1012, 1030, 1031, 1032, 1034, 1100, 1101, 1102, 1200, 1201: ok. The whole AMD app, gfx1201: ok.
Compiled only: nothing has run on a card other than the RTX 5090.
