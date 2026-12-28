# Where a Qwen4 check's time goes, and moving experts beside the guess: RTX 5080, Dec 27, 2026, evening

Claude's measurements through the API, not confirmed by Chad. RTX 5080 16 GB, Ryzen 7 9800X3D, 31 GB RAM, 128K, f16, DFlash 4 guesses, prompt lookup 6, 8 threads, experts in VRAM and RAM,
n-gram table on the SSD. Every run: `runs.txt`.

## The commit `0b0f7ef` against test4 (`932bde44`), Qwen4 UD-Q4_K_M, greedy, experts held, VRAM limited to 14.5 GB, 800 tokens, three starts each in turns
| | Now | test4 |
|---|---|---|
| Python, DFlash | 156.4 156.3 156.4 | 156.2 156.9 156.9 |
| Essay, DFlash | 113.0 114.4 114.2 | 113.7 113.6 115.3 |
| Python, no guesses | 97.5 98.5 98.4 | 98.7 98.7 98.4 |
| Essay, no guesses | 92.8 92.6 92.6 | 92.7 93.1 92.8 |

The same text in all six runs of each. The router's new build costs Qwen4 0.2 to 0.5%.

## A check's stages (`prof.sh`: `TIERLM_Q4X_PROF=32`, works in the app, not only in the standalone tool), ms, sampling on, experts following, one start, checks 3 tokens wide
| | UD-Q4_K_M | NVFP4 |
|---|---|---|
| Experts, those in RAM too | 4.67 | 3.95 |
| N-gram step | 2.27 | 2.28 |
| DeltaNet in / core / out | 1.49 / 0.62 / 0.62 | 1.49 / 0.62 / 0.62 |
| Attention in / core / out | 1.12 / 0.34 / 0.21 | 1.06 / 0.34 / 0.21 |
| Mixers (attention, ffn) | 0.55 / 0.54 | 0.55 / 0.53 |
| Router / head / shared expert | 0.65 / 0.62 / 0.59 | 0.65 / 0.62 / 0.58 |
| The whole check on the card | 14.61 | 13.85 |

6 tokens wide: 18.84 and 18.56, experts 7.27 and 6.94, attention in 1.84 and 1.79; the rest hardly grows. A guess: 1.5 ms.
**This timer changes what it times:** launching a check takes 1.85 ms with it, 0.07 without, and the n-gram rows are read only after the launch, so part of the n-gram step's 2.3 ms is the timer's. How much isn't measured.

## What was found: the card idle 1.0 to 1.3 ms after each check
`TIERLM_Q4X_GAPS=1` alone: "check to guess" 1.23 to 1.35 ms, on the host "step done" 1.07 to 1.12 (Dec 24, experts held: 0.24). That is `adapt_hot`: it trades experts between VRAM and RAM and waits for the copies.

**`TIERLM_LIVE_BESIDE` (on by default since that night; `=0`: as before):** the trades are made while the card works on the drafter's next guess, which reads no expert (`Model::moves_now`, `src/model/live.cpp`), at the latest before the next step.
DFlash and experts in RAM only, one conversation: nothing changes where all experts are in VRAM. Idle after a check: 0.21 ms against 1.04 to 1.10; the guess as before (1.53 against 1.52).

Speed, 800 tokens, the same learned experts at each start, experts following, starts in turns, new / old:
| | tok/s, new | tok/s, old |
|---|---|---|
| UD-Q4_K_M, greedy, Python | 211.5 194.2 197.3 214.7 (204.4) | 210.8 202.5 200.4 187.4 (200.3) |
| C++ `human` | 173.4 254.1 210.9 252.7 (222.8) | 175.0 186.6 181.1 220.8 (190.9) |
| Essay | 152.3 150.5 153.0 152.7 (152.1) | 138.8 145.2 134.5 143.1 (140.4) |
| NVFP4, sampling on, C++ `human` | 245.7 180.8 221.6 (216.0) | 210.5 212.3 188.5 (203.8) |
| Essay | 151.6 155.4 149.9 (152.3) | 136.8 120.1 136.2 (131.0) |

The texts differ from run to run, and with them the words kept a check, so these averages say too much. At equal words a check (`equal.py`): UD-Q4_K_M 0.29 ms less (standard error 0.31: not shown), NVFP4 0.94## Settled that night: the same text, so on by default
With a fixed amount moved each check (`TIERLM_LIVE_MB=8`, `TIERLM_LIVE_SHARE=1000`, `TIERLM_LEND_VRAM=0`) the greedy texts had differed, new against old. **The old way differs from itself too** (from characters 725, 140 and 157):
how many guesses a check gets is decided from measured times (the guess rule, the adaptive count, the rests of lookup and drafter). With the clock out of it (`TIERLM_DRAFT_COST=0`, `TIERLM_DRAFT_ADAPT=0`, lookup 0 as well),
greedy, VRAM limited to 14.5 GB, Python, C++ and essay: **old, new and old again write the same text**, 400 tokens each; and new against old in every start below.

ms a check at the same text, new / old, starts in turns, 400 tokens:
| | Python | C++ `human` | Essay |
|---|---|---|---|
| UD-Q4_K_M, first program (`=1`), one start / old before and after it | 27.67 / 28.11 27.99 | 27.22 / 27.72 27.66 | 30.00 / 30.46 30.43 |
| UD-Q4_K_M, the default | 26.88 26.85 / 27.51 27.47 | 28.64 27.56 / 28.17 28.05 | 29.79 29.72 / 30.24 30.19 |
| NVFP4, the default | 26.36 26.25 / 26.58 26.80 | 22.30 22.18 / 22.62 22.80 | 28.19 27.84 / 28.43 28.41 |
| UD-Q4_K_M, RAM pool of 8.4 GB, 10 to 16 experts a word from the SSD, one start, 200 tokens | 143.03 / 143.67 | 135.17 / 135.81 | 110.65 / 111.49 |

About 0.4 ms less, 1.5%; one start of C++ was slower (28.64), not explained. These checks are wide (every guess the block makes), so the tok/s are lower than in real use and are no model's speed.
`on-pool` and `on-pool2` in `runs.txt` made no RAM pool, whatever their name says: a pool needs `TIERLM_TEST_PC_RAM_MB=16000,12000` beside `TIERLM_RAM_POOL_MB` (`on-pool3`). `check-cards.bat nvidia` passed (no card code changed).
