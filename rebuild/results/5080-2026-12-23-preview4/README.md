# Preview 4 on the real 5080 PC, Dec 23, 2026: confirmed by Chad

The first run of the new engine on a card other than the RTX 5090. RTX 5080 16 GB (driver 616.56), Ryzen 7 9800X3D, 31 GB of RAM, his chat page, from the all-NVIDIA zip.

| Model and setup | Reply | tok/s | Words a check | Guesses kept | Fastest moment |
|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_M, 128K, **q8_0** context memory, DFlash 2 (3 guesses, up to 7), prompt lookup 4, temperature 1, thinking Low, 8 threads | the C++ `human` class, 12,666 tokens in 71.2 s | **177.8** | 3.2 | 68% | 428.4 |

- `engine new (ggml-free), DFlash 2 on it`. 4,157 of 10,240 experts in VRAM, 6,083 in RAM (12.4 GB); they followed the reply (22,832 moved in) and did 92% of the expert work in VRAM.
- The 11.5 GB on the SSD is the n-gram table, no experts. VRAM 13.3 GB with the context memory, 16.7 of 17.1 GB used.
- The end of the reply, in his screenshot, reads right.
- Prompt: 64 tokens at 245 tok/s. With experts in RAM short prompts go 16 tokens at a time.
- Not the 16-bit context memory of the official numbers.

His prompt, word for word, to repeat the test:

> hello please create for me a c++ class called human. It needs 23 properties and musst have all the methods as well. Please comment out all areas of the classs for the developer to understand it

## His second test, the same setup: an essay

| Reply | tok/s | Words a check | Guesses kept | Fastest moment |
|---|---|---|---|---|
| Essay about a whale, 4,188 tokens in 32.9 s | **127.3** | 1.6 | 47% | 218.3 |

VRAM experts did 96% of the expert work (12,017 moved in). Prompt: 37 tokens at 107 tok/s. The part of the essay in his screenshot reads right. Worked out from both lines: about 18 ms a check
for the class, 12.6 for the essay. His prompt:

> please create a 2000 word essay about a whale for me

## The released 0.9.12 (ggml) on the same PC, the same C++ prompt, confirmed by Chad

| Build | Reply | tok/s | Words a check | Guesses kept | ms a check (worked out) | Expert work in VRAM | Fastest moment |
|---|---|---|---|---|---|---|---|
| 0.9.12 | 13,864 tokens in 116.2 s | 119.3 | 4.0 | 43% | 33.5 | 87% | 274.4 |
| preview 4 | 12,666 tokens in 71.2 s | **177.8** (49% faster) | 3.2 | 68% | 18.0 | 92% | 428.4 |

The same file, 128K, q8_0. Not the same: 0.9.12's line names only prompt lookup 4 as its guessing, preview 4's DFlash 2 with 3 guesses and lookup; 0.9.12 had an embedding model
(146 MB) on the card too, and 4,359 experts in VRAM against 4,157. Prompt, 64 tokens: 209 tok/s against 245.

## 0.9.12 with guessing on: the fair match, confirmed by Chad

| Build, both 3 guesses (up to 7) and prompt lookup 4 | Reply | tok/s | Words a check | Guesses kept | ms a check (worked out) | Expert work in VRAM | Fastest moment |
|---|---|---|---|---|---|---|---|
| 0.9.12 | 9,994 tokens in 77.1 s | 129.6 | 3.6 | 69% | 27.8 | 86% | 265.1 |
| preview 4 | 12,666 tokens in 71.2 s | **177.8** (37% faster) | 3.2 | 68% | 18.0 | 92% | 428.4 |

The same prompt, file, 128K and q8_0; no embedding model this time. 0.9.12's line doesn't name its drafter. One reply each. Prompt, 64 tokens: 171 tok/s against 245.

Chad, comparing the two builds on this PC: the browser's speed and movement are "better" with preview 4. Not measured, cause not looked into.

## NVIDIA's NVFP4 file on the 5080, preview 4, confirmed by Chad

| Setup | Reply | tok/s | Words a check | Guesses kept | ms a check (worked out) | Expert work in VRAM | Fastest moment |
|---|---|---|---|---|---|---|---|
| Qwen4 NVFP4, 128K, q8_0, DFlash 2 (4 guesses, up to 7), lookup 4, **thinking off** | the same C++ prompt, 11,922 tokens in 52.9 s | **225.3** | 4.4 | 76% | 19.5 | 93% | 537.8 |

- Not to be compared one to one with the UD-Q4_K_M runs: thinking off, 4 guesses instead of 3, another file.
- A first load: the 4,690 experts in VRAM were an even share, not learned ones. 14.8 of 17.1 GB of VRAM used, so about 2 GB stayed free.
- Prompt: 65 tokens at 52 tok/s (1.3 s). 20.5 GB on the SSD: the n-gram table. The end of the reply reads right.
