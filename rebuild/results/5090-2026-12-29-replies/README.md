# The night on the RTX 5090: Qwen4's reply switches, the expert map, the VRAM left free. Dec 29 to 30, 2026

RTX 5090 (driver 621.47), Ryzen 9 9950X3D, 64 GB RAM. Claude's measurements through the API, **not confirmed by Chad and not his chat page**. Code of `17774a44`, this PC's own build (`build-gate-cu12.9`); from "The set of six" on, the same with
the load fix (`refused-load.md`), which doesn't touch replies. Qwen4-35B-A3B NVFP4, 256K, f16, all in VRAM, DFlash 2 with 4 guesses (up to 7), unless a line says otherwise. Raw output, every run: `raw/`. One job on the card at a time.

## The answer
**Turn on six:** `TIERLM_Q4X_GDN_ONE=1`, `TIERLM_Q4X_PLAN_FAST=1`, `TIERLM_Q4X_COMMIT_ASYNC=1`, `TIERLM_Q4X_TAPS_ONE=1`, `TIERLM_Q4X_ATTN_ONE=1`, `TIERLM_Q4X_GROUP=1`.

| Sampled code, 12 replies a side of 2,500 tokens, in turns | tok/s, mean (sd) | ms a check | Words a check |
|---|---|---|---|
| off (first evening run) | 598.6 (21) | 7.67 | 4.59 |
| the plan's five | 679.3 (31) | 6.94 | 4.72 |
| off (last run) | 588.1 (36) | 7.59 | 4.47 |
| **the six** | **692.5 (39)** | **6.73** | 4.66 |

A check is 11% shorter, worth about 13% in tok/s; the rest of the 18% is more words a check, which is luck of the texts. Every reply was cut at 2,500 tokens, so none was put through a compiler.
**Against the 560 floor: only Chad's chat page counts.** His 0.9.16 runs averaged about 540 there, where the API gives about 590 with everything off; 13% more would be about 610. An estimate.

## Each switch, greedy
Experts held, clock out, 900 words, Python, C++ and essay. Mean ms a check. **The text was the same in every run of every step** (156 greedy replies).

| Switch | ms | Off, same step | Runs | |
|---|---|---|---|---|
| `GDN_ONE` | 7.67 | 8.28 | 6 | the largest gain |
| `TAPS_ONE` | 8.08 | 8.28 | 6 | |
| `PLAN_FAST` | 8.10 | 8.28 | 6 | in 40 of 40 layers |
| `COMMIT_ASYNC` | 8.23 | 8.28 | 6 | within the noise alone |
| `DFL_BESIDE` | 8.41 | 8.28 | 6 | second start slow (8.71, 8.43, 8.43); 511 of 512 guesses used |
| `GROUP=1` | 8.14 | 8.24 | 6 | one Python run 8.44 |
| `ATTN_ONE=1` | 8.14 | 8.24 | 6 | slower on the 5080, faster here |
| `GDN=1`, `GDN=2` | 8.14, 8.20 | 8.24 | 6 | not tried with `GDN_ONE`, which replaces that part |
| `EX_HALF` | 8.42 | 8.24 | 6 | **slower: stays off** |

| Together | ms | Runs |
|---|---|---|
| all off | 8.24 | 6 |
| the five | 7.22 | 6, and 9 more: 7.22 |
| the five without `DFL_BESIDE` ("four") | 7.23 | 9: **`DFL_BESIDE` adds nothing** |
| four, four + `ATTN_ONE`, four + `GROUP` | 7.24, 7.12, 7.10 | 6 each |
| **the six** | **6.98** | 6 |

Checks of 1 to 8 words (guess floor 0.5, 2 starts): off 7.93 / 7.10 / 5.84, five 7.05 / 6.39 / 5.45, `ATTN_ONE=4` 8.05 / 7.09 / 5.80.

## Right, in long chats
Sampled at 0.7, lookup on, a hidden code in each chat, 3 starts x 2 chats x 3 replies of up to 3,000 words. **The five: 0 faults, 6 of 6 codes. The six: 0 faults, 6 of 6.** The async commit that crashed on this card on Dec 21 didn't.
No broken characters or loops (searched in the five's and the code replies; four read in part). Long prompts with a hidden code (381 to 11,261 tokens): 4 of 4 off, five and six, at the same speed (18,433 to 18,456 tok/s at 11,261).
Card memory at 256K: about 3,300 MB free, the same off and on.

## A small card
UD-IQ3_XXS, 128K, q8_0, held to 6,990 MB, experts held, lookup 0, 12 threads, 9 replies a side: **34.39 to 33.43 ms a check with the six, 2.8%**, the same text. `PLAN_FAST` can't run there (experts split). This PC's processor, not a laptop's.

## Where a check goes (stage timer, 8 words; the timer adds about 2 ms in all)
| ms | off | five | | off | five |
|---|---|---|---|---|---|
| experts | 2.29 | 2.30 | router | 0.81 | 0.65 |
| n-gram | 1.24 | 1.25 | mixers | 1.18 | 1.12 |
| DeltaNet in | 0.91 | 0.92 | attention in, core, out | 1.28 | 1.27 |
| DeltaNet core | 0.75 | 0.31 | head | 0.34 | 0.34 |
| DeltaNet out | 0.47 | 0.45 | commit, sampler, outputs | 0.22 | 0.04 |

Beside the check (light timer, off): the guess 1.23 ms, the host between 0.17. **What is left to win: the experts, the n-gram step and the guess.**

## The expert map (`TIERLM_Q4X_PICKS=1`)
| Test | Off | On |
|---|---|---|
| NVFP4, no guessing, 3 x 600 words | 0 picks, 192,000 missing (the fault) | **192,000 picks, none missing**, the same text; 255.6 and 254.3 tok/s (a compile was running) |
| its cost beside "four", greedy, 6 runs | 7.237 ms | 7.245 ms |
| as users have it, adaptive, lookup 4, 6 runs | 6.520 ms, 456.0 tok/s | 6.535 ms, 456.5 tok/s; the same text |
| NemoChonk, experts in RAM, 2 x 300 words | 84,000 picks, 36,000 missing | the same, the same text, 64.9 tok/s both |

Under the 0.5% the plan allows. NemoChonk's 36,000 "missing" are there without the switch too: not looked into. **Nobody has looked at the map on the page yet.**

## VRAM left for other programs (`TIERLM_APPS_MB`; Chad's idea)
UD-IQ3_XXS, 128K, q8_0, held to 6,990 MB, 3 guesses, lookup 4, 12 threads, VRAM experts following, greedy, 9 replies each, in turns.

| Kept, MB | ms a check | tok/s | Lent experts |
|---|---|---|---|
| 512 (now) | 17.00 | 194.4 | about 1,910 |
| **300** | **16.04** | 200.2 | about 2,080 |
| 200 | 16.32 | 202.1 | about 2,155 |

300 is about 3 to 6% faster; 200 shows nothing more. Runs differ by up to 2 ms, so the size is rough. Not tested: another program taking card memory during a reply. Nothing gives lent experts back then, so the default stays until that exists.

## Compiled
`check-cards.bat nvidia` and `amd` ok with `17774a44`; `amd` again with the load fix. The six ran on the RTX 5090 and nothing older; nothing ran on AMD.

## Not run
The chat page; 65,000-token prompts; complete code through a compiler; several chats at once; pictures; other KV types with NVFP4; other models with the six; `DRAFT_COST_WHOLE`, `DFL_ROUND`.
