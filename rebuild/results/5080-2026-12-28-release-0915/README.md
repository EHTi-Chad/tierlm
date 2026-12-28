# 0.9.15's code against 0.9.14 on a real 16 GB card, Dec 28, 2026, afternoon

Claude's measurements, not confirmed by Chad. RTX 5080 16 GB, Ryzen 7 9800X3D, 31 GB RAM, a SATA SSD. A full build (`build-release`, RTX 20 to 50) of `5154e80`, whose engine and app code is `9914e0b`'s, the 0.9.15 zip's;
**the zip itself (on the 5090 PC) was not run here.** Old: the released 0.9.14's own program. 128K or the model's limit, f16. In turns: old, new, new, old. Every run: `runs.txt`.

**No fault found, nothing shown to be slower. Long prompts 8% to 2.3 times as fast, the same with Inkling 2 and from the SSD.**

## Experts kept still, greedy, 400 tokens (`speed-pair.py`), 0.9.14 to new, two starts each, averaged
| Model | Prompt of about 6,000 tokens | C++ | Essay | Python |
|---|---|---|---|---|
| GLM-4.7-Flash Q4_K_M | 2,537 to 2,746 | 50.9 to 52.9 | 50.9 to 52.8 | 50.9 to 52.9 |
| Qwen4 UD-Q4_K_M, DFlash | 2,794 to 4,704 | 107.2 to 103.5 | 73.7 to 75.9 | 109.2 to 105.6 |
| Qwen4 NVFP4, DFlash | 3,094 to 5,596 | 121.1 to 117.1 | 90.9 to 81.1 | 118.3 to 128.3 |
| Qwen3.8-9B Q8_0, MTP | 5,716 to 6,493 | 170.1 to 175.3 | 131.3 to 112.5 | 181.7 to 176.0 |
| Qwen3.6 Q6_K | 1,558 to 1,950 | 66.5 to 68.3 | 66.6 to 68.5 | 66.6 to 68.4 |
| Llama 3.2 3B | 13,898 to 15,708 | 191.2 to 203.4 | 191.5 to 203.4 | 190.4 to 203.3 |
| Qwen2.5 3B | 14,075 to 15,686 | 190.5 to 200.7 | 190.1 to 200.9 | 190.4 to 200.9 |
| Qwen3 4B | 10,161 to 11,322 | 151.6 to 160.5 | 151.8 to 160.8 | 151.9 to 160.5 |
| Gemma 3 4B | 13,307 to 15,250 | 159.5 to 159.3 | 159.4 to 160.0 | 159.5 to 159.9 |
| Gemma 3 27B Q4_K_M | 899 to 2,062 | 14.4 to 14.4 | 14.4 to 14.4 | 14.4 to 14.4 |
| OLMoE (4K, no long prompt) | | 497.7 to 531.1 | 500.5 to 532.8 | 497.8 to 532.9 |
| Qwen3-Coder-Next, from the SSD | 54 to 57 | 11.9 to 11.2 | 16.1 to 16.7 | 14.1 to 15.7 |

The texts differ (the prompt readers and the norm changed), and with guessing one greedy text is one sample. **The 9B's slower essay was luck:** 12 sampled code and 12 essay replies of 700 tokens a build: code 171.3 to 176.8, essay 129.5 to 133.2
(standard errors 2.5, 2.3, 1.8, 1.2), a check 11.9 to 11.6 ms, words a check 2.72 to 2.75. NVFP4's slower essay had fewer guesses kept too (1.4 words a check against 1.6; not repeated in this mode; with experts following it is level, below).
A real cost in this mode: NVFP4 keeps 15 layers of experts on the card, not 16 (the reader of 4,096 at once takes about 110 MB more, and 230 MB more is kept free).

## VRAM experts following (`live.sh`; sampled replies of 700 tokens, seed 1)
| Model | About 380 / 1,300 / 2,900 / 11,300 tokens | Code | Essay |
|---|---|---|---|
| Qwen4 UD-Q4_K_M, 0.9.14 | 873 1,608 2,156 2,396 | 184.4 | 132.5 |
| new | 888 1,842 3,157 3,871 | 183.3 | 136.7 |
| Qwen4 NVFP4, 0.9.14 | 970 1,721 2,265 2,505 | 191.6 | 145.7 |
| new | 1,004 1,939 3,301 4,200 | 200.7 | 143.3 |
| GLM-4.7-Flash, no guessing, 0.9.14 | 1,028 2,157 2,456 2,222 | 107.8 | 114.6 |
| new | 1,052 2,257 2,699 2,452 | 112.4 | 119.4 |
| Inkling 2 Mini, newer layout, no guessing, one start each, 0.9.14 | 842 2,068 2,127 1,981 | 53.5 | 56.5 |
| new | 859 2,145 2,158 2,012 | 53.7 | 57.0 |

Hidden codes: all found but GLM's at 343 tokens, wrong in both builds (known). 1.8 GB of the card free at its fullest in every one.
**NemoChonk UD-Q8_K_XL, VRAM, RAM and SSD, no guessing** (`use.sh`): code 18.1 to 18.1, essay 20.0 to 19.3, a 2,471-token prompt 22 to 23 tok/s, its code found; load 190 s both.
It falls from run to run (18.6 18.4 17.8 17.6) in both builds, as the RAM pool got smaller each time (23.1 to 22.6 GB).
**The memory promise** (`TIERLM_COMMIT_AHEAD`) worked with Coder-Next and NemoChonk: the log says a larger page file was asked for; every load went through, and the page file was not larger afterwards.
**Pictures** (Qwen3.5-9B, new build): two pictures, eight colours right.

## One wrong answer, looked into: Qwen2.5 3B
The new build said the wind on day 101 was west (it was east; 0.9.14: east). `days.py`, 60 such questions, each in its own 6,157-token text: 0.9.14 47 right, new 46, new with `TIERLM_Q4X_NORM_WIDE=0` 47, the very misses of 0.9.14.
Against the exact answer (`plain_ref`, 300 tokens): word by word 0.00351 with the new norm, 0.00333 with the old; whole prompts 0.00231 and 0.00213; the same first word 98% and 100% both ways. So a small model tipping over on rounding, not a fault.

## Not run
The zip itself, the chat page, "Find the fastest settings", `TIERLM_HOT_EVEN=0` against it on a real card (nothing was slower, so not taken apart), a card really smaller than 16 GB, chats past 11,440 tokens, several connections, whole replies read (their beginnings were; some endings),
Qwen4 UD-IQ3_XXS (its files here were deleted that day, Chad's word: C: was full).
