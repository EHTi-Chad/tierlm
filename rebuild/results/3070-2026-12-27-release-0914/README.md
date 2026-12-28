# 0.9.14 on Chad's RTX 3070 laptop, Dec 27, 2026, night

Chad's own run in his chat page (Brave), one reply. RTX 3070 Laptop 8 GB, driver 617.42, Ryzen 9 5900HX, 31 GB RAM. The page says v0.9.14.
Qwen4-35B-A3B UD-IQ3_XXS, 131,072 tokens, **q8_0**, 12 threads, DFlash 2 with 4 guesses (up to 7), prompt lookup 4, VRAM experts following (VRAM 2.6 GB of weights / RAM 14.4 / SSD 11.5: the n-gram table).

C++ `human` class, 7,118 tokens after a 56-token prompt: **44.2 tok/s** (160.9 s; fastest moment 69.7), 4.1 words a check, 90% of guesses kept (lookup 3 of 30). Prompt: 58 tok/s. The end of the reply, as seen in the picture, is whole and sensible; the code wasn't compiled.
Not f16, so not the model's real number by the project's rule.

| Laptop, the same kind of prompt | KV | tok/s | Words a check | ms a check (worked out) |
|---|---|---|---|---|
| 0.9.14 | q8_0 | 44.2 | 4.1 | 93 |
| 0.9.13, first test zip | q4_0 | 52.8 | 4.3 | 81 |
| Preview 6 | q8_0 | 30.6 | | |

One run each, different texts, and 3 guesses in the 0.9.13 run: the gap to 52.8 can't be put on the build. q8_0 needs more of the card than q4_0, which leaves fewer experts there.

**Doubtful on the page:** "VRAM experts did 99% of the expert work (2,161 moved in)", with 61 busiest experts in VRAM besides the lent ones; the 0.9.13 run said 53% with 921 and 17,418 moved in. And 6.68 of 8.59 GB used, so about 1.9 GB free. Not explained.

## Qwen3.6-35B-A3B MXFP4_MOE, the same night, 0.9.14

Chad's own run, one reply. 131,072 tokens, **q8_0**, 8 threads, its own MTP block with 3 guesses (up to 8), prompt lookup 4, VRAM experts following (VRAM 3.5 GB / RAM 18.9 GB of weights, no SSD; 398 busiest experts, learned from about 87 words).
C++ `human` class, 3,598 tokens after a 44-token prompt: **53.0 tok/s** (67.9 s; fastest moment 81.3), 4.4 words a check, about 83 ms a check (worked out). Prompt: 78 tok/s. The part in the picture is sensible code with a proper end; not compiled.
8.05 of 8.59 GB used, so about 0.5 GB free, as meant: the 1.9 GB free above is not on every model.
Not f16. No earlier run of this file on the laptop to compare with; the same model without guesses not tried there (on the 5080 no guessing was faster).
