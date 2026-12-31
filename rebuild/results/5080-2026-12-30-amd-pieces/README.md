# AMD: prompt products with few rows, cut in pieces (`TIERLM_Q4X_PREFILL_STREAM_CUT=1`), Dec 30, 2026, 5080 PC

Claude's work, not confirmed by Chad. **Nothing here has run on an AMD card.** The times are an RTX 5080 making AMD's choices (`TIERLM_Q4X_TEST_AMD=1`): not what a Radeon will do.

## What it is
A product with few rows makes few blocks, so most of the card waits. NVIDIA's streamed kernel cuts such a row in up to 32 pieces that run beside each other and are added up after; AMD's (`gemm_st.cuh`) couldn't.
Now it can, for every type it takes (NVIDIA's only Q8_0). Used where NVIDIA's is: short products (`gemm_cut`), the mixers' down products (324 rows of 8,192), DeltaNet's beta and alpha. Off unless asked for; needs `TIERLM_Q4X_PREFILL_STREAM=1`.

The short-prompt cut alone would give a 9070 XT little: its 64 compute units are full from about 200 tokens on. The mixers' product is starved at every length, so that is where the gain is.

## The kernel alone, RTX 5080 (`engine/kernels/tests/st_gpu.cu`)
35 cases (Q8_0, Q4_K, Q6_K): every piece the same bits as `k_gemm` on that stretch alone. 324 rows of 8,192, Q8_0, ms: 1,024 tokens 0.187 to 0.070 (8 pieces), 376 tokens 0.187 to 0.031 (16), 200 tokens 0.185 to 0.023 (32).

## In the engine (Qwen4 UD-Q4_K_M, 128K, f16, 8 threads, experts spilling to RAM; both sides with start choice 1 of `amd-test3`)
Prompts, tok/s, experts moving, two starts each; the hidden code found every time:
| Tokens | Off | On | Gain |
|---|---|---|---|
| 381 | 818, 818 | 859, 855 | 5% |
| 1,349 | 1,719, 1,715 | 1,746, 1,794 | 3% |
| 2,893 | 2,788, 2,797 | 2,878, 2,883 | 3% |
| 11,255 | 3,326, 3,332 | 3,452, 3,444 | 4% |

"mix down" (`TIERLM_Q4X_PREFILL_PROF=2`): 16.9 to 3.2 ms at 376 tokens, 65 to 23 at 4,096. "DeltaNet in" didn't change (55 to 56 ms): this file's beta and alpha are not where its time goes.

**Is it right?** Adding up in another order rounds differently. The next word's probabilities after 60 prompt lengths, 40 to 6,000 tokens (`raw/cut-kl.sh`):
| | Mean KL | Median | Worst | Same top word |
|---|---|---|---|---|
| Whole products to pieces | 0.0345 | 0.0050 | 1.13 | 57 of 60 |
| NVIDIA's defaults to whole | 0.0252 | 0.0061 | 0.50 | 57 |
| NVIDIA's defaults to pieces | 0.0242 | 0.0059 | 0.32 | 56 |

So one length moved a lot, but with pieces it is no farther from NVIDIA's reader than without. With the switch off, the same bytes as before the change.

## What is left in a short prompt
At 376 tokens 201 of 271 ms is the experts, nearly all of it copying 10.5 GB from RAM: the link's speed, not the card's.

## Not tested
Any AMD card; greedy text; q8_0 context memory with it; the other families; NVIDIA's older cards not compiled.

## The zip: `tierlm-0.9.17-amd-test4-windows-rx9070.zip`
Code of `3036d7a`, gfx1201, 285,278,539 bytes, SHA-256 `2e40dfc4742f6025d91ce1a92e552cd75664de6f8a3e75e651f54b49e5e3c0dc`. Unpacked on the 5080 PC: the page opens, the four start choices set the right switches, nothing private found.
No model was loaded with it: this PC has no AMD card. The engine compiles for all 11 AMD targets.
