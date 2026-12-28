# Basalt against tierlm on Chad's RTX 5090, Dec 27, 2026, 8:43 PM

Chad's own runs, one reply each: the C++ `human` prompt, Qwen4-35B-A3B NVFP4, 256K, f16, temperature 1, top-p .95, top-k 20.

| | Basalt | tierlm test4 (`932bde44`) |
|---|---|---|
| tok/s | **675.4** | 467.4 |
| Tokens | 9,594 in 14,205 ms | 13,310 |
| Words a check | 4.39 | 4.9 |
| Guesses kept | 7,407 of 10,171 (73%) | 80% |
| Guesses a check | 4.65 | not known |
| ms a check | **6.5** | 10.5 |

Basalt's words and ms a check are worked out from its log line (checks = tokens written less guesses kept: 2,187). Ours come from the page's summary (ms worked out).
Basalt's page had Thinking switched on; whether it thought isn't known. Its start-up: 33.3 GB loaded in 17.0 s, 19.1 GB of it on the card, 14.2 GB in RAM, all expert work in VRAM.

**So the gap is the time a check, not the guessing:** 6.5 ms at our 4.9 words would be about 750 tok/s; 675 needs 7.3 ms. Through the API on the same card we measured 7.2 to 7.7 ms on Dec 22: about 3 ms more in his chats, not explained.

## The whale essay, 8:44 PM, in the same chat (prompt of 8,290 tokens)
| | Basalt | tierlm, Dec 21, 256K, f16, his chat page (another build, a new chat) |
|---|---|---|
| tok/s | **349.9** | 220.9 |
| Tokens | 5,720 in 16,350 ms | 2,253 |
| Words a check | **1.85** | 1.3 |
| Guesses kept | 2,634 of 5,258 (50%), 1.7 a check | |
| ms a check | 5.3 | 5.9 |

Prompt: 8,239 tokens read in 285 ms, **28,929 tok/s**. In prose the gap is mostly words a check, in code it is time a check.

Chad, 8:50 PM: Basalt read the "qwen4-50k" prompt test at **20,813 tok/s**.
