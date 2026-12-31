# 0.9.17 on Chad's RTX 3070 laptop, Dec 30, 2026, night

Chad's own runs, one reply each, from the page's copied line. RTX 3070 Laptop 8 GB, driver 617.42, Ryzen 9 5900HX, 31 GB RAM. Qwen4-35B-A3B UD-IQ3_XXS, 131,072 tokens, KV **q8_0**, then **f16**, 1 connection, 12 threads,
VRAM experts following, 3 guesses (up to 7), prompt lookup 4. VRAM 3.5 / RAM 13.7 / SSD 11.5 GB (f16: 3.0 / 14.2 / 11.5): the released line, which counts the model alone, not all the memory used.

| Version, context memory | Reply | tok/s | Words a check | ms a check (worked out) |
|---|---|---|---|---|
| 0.9.16 (`3070-2026-12-29-chad-0.9.16`), q8_0 | 7,088 tokens | 59.1 | 4.5 | 76 |
| **0.9.17**, q8_0 | 4,815 tokens | **64.9** (most 104.8) | 4.7 | 72 |
| **0.9.17**, f16 | 9,218 tokens | **60.2** (most 118.2) | 4.7 | 78 |

At q8_0 10% faster than 0.9.16, part of it from more words kept a check. One reply each, and the prompts aren't known to be the same. Prompt speed not timed (50 tokens).

**The 16-bit load that 0.9.16 refused ("DeltaNet memories not on the card") works in 0.9.17:** f16 at 128K loaded and wrote 9,218 tokens, the q8_0 run sent before it. 7% slower than q8_0: 0.5 GB less of the model
is in VRAM, and the reply is twice as long, so the type alone isn't shown to be the cause. Not known: whether the text reads right; "Find the fastest settings" at f16, which is where 0.9.16 failed.
