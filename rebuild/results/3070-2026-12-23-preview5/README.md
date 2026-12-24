# Preview 5 on Chad's RTX 3070 laptop: nonsense text, found and fixed, Dec 23 and 24, 2026

RTX 3070 Laptop 8 GB, Ryzen 9 5900HX, 31 GB RAM, Qwen4 UD-IQ3_XXS from VRAM, RAM and SSD (3.4 / 14.0 / 11.5 GB), 128K, q8_0, DFlash 3 guesses. **His test: nonsense, 1,771 tokens at
23.6 tok/s (not a speed: the text is wrong), 0 guesses kept.** The card showed 5.25 of 8 GB used: not explained yet.

**Cause:** the one-launch stream mixer (`k_hc_read`, `TIERLM_Q4X_HC_READ=1`, on in the start files). Its loads of what other blocks wrote (`hcr_ldcg`, `hcr_ldcg4`) were `asm` without
`volatile` and `"memory"`, so the compiler could move them before the wait. In the sm_86 code of the 8-column build it did (seen in the PTX: loads at the kernel's start, the wait 1,400 lines later).
Qwen4 and Flash-Next only. The RTX 20 doesn't use this kernel; the RTX 40 build was not looked at. On the RTX 50 the text was always right.

**Found on the 5090** with a build that holds sm_86 code only (`rebuild/referee/old-card-test.bat`) and `TIERLM_Q4X_TEST_CC=8`; Claude read the replies (Qwen4 UD-IQ3_XXS, all on the card, 32K, f16):

| Run | Text |
|---|---|
| Preview 5 with AVX2 forced, 7.7 GB card, 18 GB RAM free, SSD, 128K, q8_0, DFlash (RTX 50 card code) | right |
| RTX 30 card code | nonsense, the same kind |
| the same, as an RTX 20 / HC_READ off | right / right |
| the same, DENSE2, TC or ROUTER2 off / no recorded graphs | nonsense |
| RTX 30 card code with the fix, DFlash 3 (196 of 316 guesses kept) | right, a 1,690-token prompt too |

For preview 5: `set "TIERLM_Q4X_HC_READ=0"` in its start file. Not tested: the fix on the laptop itself.

**Other models' RTX 30 code on the 5090, Dec 24** (`rebuild/referee/zip-chat.py`, a short and a 1,600-token prompt, no guessing, 32K; replies read by Claude, all right): Gemma 4 E4B Q4_K_M,
gpt-oss-20b (card only), Qwen3.6-35B-A3B Q4_K_M, Gemma 4 26B UD-Q4_K_M (card limited to 7.7 GB), Qwen4 UD-IQ3_XXS set up like the laptop (AVX2, SSD, 128K, q8_0, DFlash; the short prompt).
Not run: the RTX 20 and 40 builds.

**The last three, Dec 24 morning** (the same RTX 30 build, 128K, f16, no VRAM limit, a 30-token and a 1,550 to 1,680-token prompt; replies read by Claude, all right):

| Model | Setup | Reply, short / long prompt (tok/s, on the 5090, one run each) |
|---|---|---|
| Qwen3.8-27B Q6_K | all on the card, 3 guesses | 141 / 98 |
| NemoChonk UD-Q8_K_XL | VRAM and RAM, 2 guesses, ggml reading prompts; 250 tokens, thinking only | 82 / 82 |
| the same | our prompt reader, no guessing; 250 tokens, thinking only | 100 / 90 |
| the same | our prompt reader, 2 guesses; 1,500 and 805 tokens, with answers | 136 / 123 |
| Flash-Next UD-IQ3_XXS | VRAM and RAM, its n-gram table on the SSD, no guessing | 39 / 43 |

These speeds are the 5090's with older code, not an RTX 30 card's. Not run with this code: these three limited to 8 GB, and NemoChonk with the RAM pool or its experts on the SSD.
NemoChonk won't be run on the laptop: Chad has no room for it there.

**Preview 6** (`dist`, sha256 a6f43e46..., on GitHub since Dec 24): in its PTX no such load comes before the wait on sm_86, 89 or 120 (the old sm_86: 3, 15 and 3 of them at 1, 8 and 16 columns).
Its Qwen4 reply here is right, card limited to 7.7 GB. Its start file logs lent memory (`TIERLM_LEND_LOG=1`).

**Chad's second test on the laptop, preview 5, Dec 24: the first right text from the new engine on a real RTX 30 card.** Qwen3.6-35B-A3B MXFP4_MOE (22.4 GB of weights: VRAM 5.1, RAM 17.3 GB, no SSD),
64K context, q8_0, 8 threads, experts following, MTP 2 guesses (adaptive up to 8) and prompt lookup 4. A C++ class, 4,696 tokens after a 39-token prompt: **49.6 tok/s**, highest 68.7; 4.3 tokens a check, 93% of
guesses kept; VRAM experts did 48% of the expert work. The page showed 8.19 of 8.59 GB of the card used, so the low VRAM use seen with Qwen4 (128K, SSD) isn't on every model. The end of the reply was seen (screenshot), not all of it.
The old engine's published 44.0 tok/s there was another file (UD-Q3_K_XL, 17 GB) and other prompts (0.8.7), so not a like-for-like comparison. This model doesn't use the mixer that had the bug.

**Preview 6 on the laptop, Chad's test, Dec 24: Qwen4 writes right text on the real RTX 3070; the fix works.** UD-IQ3_XXS, 128K, q8_0, 8 threads, experts following, DFlash 3 guesses (adaptive up to 7),
lookup 4, VRAM 3.4 / RAM 14.0 / SSD 11.5 GB. A C++ class, 7,266 tokens after 56: **30.6 tok/s**, highest 48.0; 4.2 tokens a check, 90% of guesses kept; VRAM experts did 55% of the expert work (18,659 moved in).
The end of the reply was seen (screenshot), not all of it. The 0.9.12 number there, 31.9, was at 32K with no guessing: not like for like.
**"5.25 of 8 GB" explained:** the page's VRAM box (5.24 GB) counts the attention, the context memory and the 337 fixed experts. The line under it starts with 8.19 GB (cut off in the picture; the Qwen3.6 run's said 8.19 used of 8.59),
so the card is full: the rest is mostly a long prompt's working memory, lent to experts while replies are written. From the page, not from the log. The box leaves the lent experts out and so reads as if the card were half empty.
