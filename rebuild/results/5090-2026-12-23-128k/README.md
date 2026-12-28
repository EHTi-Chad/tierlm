# The real numbers: 128K context, 16-bit context memory, Dec 23, 2026

Chad's rule since Dec 23: every model is tested at 128K, 16-bit. New engine, sampling on, through the API (nothing drawn), one start each. Order: as
listed, twice. Claude's measurements, not confirmed by Chad. "15.3 GB": the RTX 5090 limited to that much, all of this PC's RAM.

| Model and setup | Code, every run in order | Average | Essay |
|---|---|---|---|
| NemoChonk UD-Q8_K_XL, card and RAM, 2 guesses, 700 tokens | 117 129 124 115 | **121** | 97 96 |
| The same, no guessing | 97 97 102 97 | **98** | 93 91 |
| Qwen3.6-35B-A3B Q4_K_M, all on the card, 800 tokens | 273 276 276 276 | **275** | 276 276 |
| The same, 15.3 GB, the rest in RAM (a) | 173 194 179 197 | **186** | 192 192 |
| Qwen3.8-27B Q6_K, all on the card, 3 guesses, 800 tokens | 169 148 165 150 | **158** | 115 111 |
| The same, no guessing, 500 tokens | 59 | **59** | 59 |
| Qwen3.8-27B, 15.3 GB, the rest in RAM, 3 guesses, 300 tokens (a) | 17 18 | **18** | 12 |
| The same, no guessing, 120 tokens (a) | 6 | **6** | 6 |
| gpt-oss-20b MXFP4, all on the card, 1,000 tokens (old engine, published: about 270) | 274 274 274 274 | **274** | 274 274 |
| gpt-oss-120b MXFP4, card and RAM, 800 tokens (old engine, published: 83 to 86 at 32K) | 71 88 83 91 | **83** | 87 92 |
| gpt-oss-120b, the 5080 PC imitated (15.3 GB card, 23.5 GB of RAM free, the rest from the SSD), 400 tokens | 15 13 14 | **14** | 17 |

(a) A build ran at low priority during part of these: they may read a little low.
Not yet at 128K: Qwen4 (its floor test is at 256K), Flash-Next, NemoChonk with the 5080 PC imitated.
