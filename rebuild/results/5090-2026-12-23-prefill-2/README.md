# Our own prompt reader passes ggml's at 2,000 tokens, not yet at 500 and 1,000, Dec 23, 2026 (afternoon)

Follows `5090-2026-12-23-prefill`, same setup: RTX 5090, Qwen4 NVFP4, 128K, everything on the card, the first 2,000 tokens of this repo's documents, the card
warmed up, `TIERLM_Q4X_PREFILL=1 TIERLM_Q4X_PREFILL_MAX=2048`, still off by default. Scripts: `rebuild/referee/prefill`. Claude's measurements.

## Speed, quick build (few weight types), 16-bit context memory, one start each
| Reader | tok/s |
|---|---|
| ggml's | 9,854 (first) 11,308 11,389 11,418 |
| Ours this morning (`d10d7ed2`, the full build) | 10,190 10,253 10,304 10,355 |
| + attention with queries, weights and outputs in registers (`attn_r.cuh`): 19.9 to 4.1 ms | 11,368 11,325 11,345 11,328 |
| + the mixers' norm a small block a stream copy (`k_pf_hc_norm1`): 13.8 to 7.6 ms | 11,809 11,831 11,788 11,795 |

## Speed, the full build, ours and ggml's in turns (every run; the first of each start reads slower)
| Prompt | Ours | ggml's |
|---|---|---|
| 2,000 tokens, start 1 | 11,783 11,795 11,798 11,793 | 9,089 10,500 10,622 10,570 |
| start 2 | 11,619 11,667 11,819 11,797 | 9,506 11,274 11,353 11,356 |
| start 3 | 11,712 11,799 11,863 11,836 | 9,436 11,320 11,318 11,506 |
| 1,000 tokens, one start | 8,998 8,986 9,020 9,057 | 8,548 10,290 10,701 10,867 |
| 500 tokens, one start | 5,555 6,548 6,578 6,641 | 5,804 8,684 8,467 8,745 |
| 2,000 tokens, 8-bit context memory, one start | 10,219 10,298 10,273 10,283 | 9,660 11,264 11,485 11,513 |

**Ours is slower than ggml's on shorter prompts and with 8-bit context memory.** From the three lengths, worked out: about 45 to 50 ms a prompt whatever its length, then 60 us a token;
ggml's: about 20 ms, then 78 us. The 8-bit loss (22 ms) is probably `k_attn_r` turning each number into f16 with ordinary loads, not async copies: read from the code, not timed apart.

## Right? 24 prompt lengths (150 to 1,990) against word-by-word reading (16-bit)
| Reader | Mean KL | Median | Worst | Same top word |
|---|---|---|---|---|
| ggml's (this morning) | 0.036 | 0.026 | 0.114 | 22 |
| Ours this morning | 0.0166 | 0.0126 | 0.057 | 22 |
| + `attn_r.cuh` | 0.0154 | 0.0106 | 0.071 | 22 |
| + `k_pf_hc_norm1` | 0.0138 | 0.0072 | 0.056 | 22 |
| The same bits in the full build; with 8-bit context memory (`TIERLM_KV_TYPE=q8_0`) | 0.0154 | 0.0116 | 0.048 | 23 |
| 8-bit, the old attention (`TIERLM_Q4X_PREFILL_ATT=0`) | 0.0144 | 0.0104 | 0.053 | 21 |

The 8-bit rows are compared with the 16-bit word-by-word reading.

## Switches
`TIERLM_Q4X_PREFILL_ATT=0`: attention by threads, `1`: `attn_t.cuh`'s, unset: `attn_r.cuh`'s (NVIDIA, RTX 30 and newer; others keep the threads).
`TIERLM_Q4X_PREFILL_NORM1=0`: a token's four copies in one block.

## Where the time goes now (`PROF=2`, ms of 161, slower than without the timer)
Experts 42 (gate and up 28, down 14), mixers 33 (down 10, norm 8, up 7, gate 6, z 2), DeltaNet's scan and the rest 25, its products in 17, shared expert and sum 9,
attention's products in 9, products out 9, attention 4.

Why it was slow: the old attention sent every key and value through shared memory once a query row; the first tensor-core version sent the weights through it twice. The norm's
block took a whole SM and waited there on its own loads.
