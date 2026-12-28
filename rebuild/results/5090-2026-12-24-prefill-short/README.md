# Our Qwen4 prompt reader passes ggml's from 500 tokens up, Dec 24, 2026

Follows `5090-2026-12-23-prefill-2` (ahead at 2,000 tokens, behind at 500 and 1,000). RTX 5090, Qwen4 NVFP4, 128K, 16-bit context memory, everything on the card, quick build
(few weight types), `TIERLM_Q4X_PREFILL=1 TIERLM_Q4X_PREFILL_MAX=2048`: still off by default. Claude's measurements.

## Speed: tok/s, the middle of 6 runs after a first, one load each (`rebuild/referee/prefill/times.sh`), ours and ggml's in turns
| Reader | 250 | 500 | 750 | 1,000 | 1,500 | 2,000 |
|---|---|---|---|---|---|---|
| ours, start 1 | 4,969 | 8,967 | 9,913 | 11,410 | 11,813 | 12,580 |
| ggml's, start 1 | 5,036 | 8,499 | 9,727 | 10,447 | 10,977 | 11,072 |
| ours, start 2 | 5,180 | 9,009 | 9,914 | 11,450 | 11,782 | 12,596 |
| ggml's, start 2 | 5,052 | 8,511 | 9,735 | 10,598 | 10,978 | 11,045 |
| ours, 8-bit context memory (ggml's not run with it today) | 4,868 | 8,518 | 9,296 | 10,610 | 10,812 | 11,020 |
| ours before today (500, 1,000, 2,000 with the stage timer on) | | about 6,100 | | about 8,500 | | about 11,100 |

Earlier the same day: ggml's 6,055 and ours 5,935 at 250. So at 250 the two are level, and that length moves from start to start.

## What was slow
The stage timer at 500, 1,000 and 2,000 tokens: experts 30, 43 and 47 ms. The f16 expert kernel ran only from about 1,500 tokens on, because its blocks are 64 tokens wide and at 500 tokens an expert
has about 16. And the plain products took the same time at 250 tokens as at 1,000: 32 blocks for 170 SMs.
| Change | Switch |
|---|---|
| NVFP4 experts on the f16 tensor cores at every length, 32 columns a block, two stages of K (16 wide: the same speed; 64: slower at every length) | `TIERLM_Q4X_PREFILL_BN=16`, `32`, `64`; `TIERLM_Q4X_PREFILL_FP4=0` |
| Short products cut in up to 8 pieces of K, added up after (`gemm_cut`); the mixers' down products in 16 or 32 pieces up to 512 and 256 tokens | `TIERLM_Q4X_PREFILL_CUT=0` |
| The sparse attention's indexer reads the exact numbers, in pieces, as replies do: about 3% at 500 tokens | `TIERLM_Q4X_PREFILL_IXF=0` |

## Right? Against word-by-word reading (KL, lower is better; `lens.sh`)
| Reader | Lengths | Mean | Median | Worst | Same top word |
|---|---|---|---|---|---|
| ours, now | 24 (150 to 1,990) | 0.0172 | 0.0148 | 0.048 | 22 |
| ours, products not cut | the same | 0.0189 | 0.0131 | 0.058 | 22 |
| ours, now | 50 (101 to 1,424) | 0.0120 | 0.0090 | 0.075 | 46 |
| ours, the int8 expert kernel | the same | 0.0123 | 0.0078 | 0.106 | 46 |
| ggml's | the same | 0.0334 | 0.0236 | 0.191 | 45 |
| ours, now, experts in RAM (15.3 GB of card) | 35 (101 to 1,937) | 0.0133 | 0.0091 | 0.068 | 35 |

- 32 and 64 columns a block give the same bits. On Dec 23 the 24 lengths gave 0.0138: 24 are too few to tell 0.014 from 0.017, the 50 show no loss.
- The indexer's keys don't touch this test (they matter past 2,048 tokens of context). Compared directly at 500 tokens: 0.4% apart (rms), least cosine 0.9997, the size of the 8-bit input's rounding.

Not done: a reply read by a person with the reader on; a chat going on past 2,048 tokens after it; the speed with experts in RAM; the full build; UD-Q4_K_XL and other files; any other card.
