# 0.9.17 on Chad's RTX 3070 laptop, Dec 30, 2026, night

Chad's own run, one reply, from the page's copied line. RTX 3070 Laptop 8 GB, driver 617.42, Ryzen 9 5900HX, 31 GB RAM. Qwen4-35B-A3B UD-IQ3_XXS, 131,072 tokens, KV **q8_0**, 1 connection, 12 threads,
VRAM experts following, 3 guesses (up to 7), prompt lookup 4. VRAM 3.5 / RAM 13.7 / SSD 11.5 GB: the released line, which counts the model alone, not all the memory used.

| Version | Reply | tok/s | Words a check | ms a check (worked out) |
|---|---|---|---|---|
| 0.9.16 (`3070-2026-12-29-chad-0.9.16`) | 7,088 tokens | 59.1 | 4.5 | 76 |
| **0.9.17** | 4,815 tokens | **64.9** (most 104.8) | 4.7 | 72 |

10% faster, part of it from more words kept a check. One reply each, and the prompt isn't known to be the same. Prompt speed not timed (50 tokens). It loads at 8-bit; **16-bit after 8-bit, the load that was refused, is not tried yet.**
