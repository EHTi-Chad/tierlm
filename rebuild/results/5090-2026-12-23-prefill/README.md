# Our own prompt reader (prefill) for Qwen4, Dec 23, 2026: in progress, off by default

`TIERLM_Q4X_PREFILL=1 TIERLM_Q4X_PREFILL_MAX=2048`. RTX 5090, Qwen4 NVFP4, 128K, 16-bit, everything on the card, the first 2,000 tokens of this repo's own documents, the card warmed up (the same
prompt again in one load). Scripts: `rebuild/referee/prefill`. Claude's measurements.

| Reader | tok/s |
|---|---|
| ggml's, to beat | 10,219 11,327 11,504 11,524 |
| Ours as written on Dec 20, 512 at once | 2,825 to 2,826 with tensor cores; 3,130 without them at 2,048 at once |
| Mixers and router over the whole prompt | 5,886 to 5,914 |
| + Q8_0 products streamed (`gemm_q8.cuh`) | 7,204 to 7,276 |
| + NVFP4 experts on f16 tiles with their scales inside (`gemm_fp4.cuh`) | 7,267 to 7,476 |
| + the n-gram step over the whole prompt (29 to 2.5 ms) | 8,081 to 8,124 |
| + words looked up on the card, DeltaNet's scan with 4 rows a thread (27 to 15 ms) | 9,287 to 9,331 |
| + single rows spread over the card, buffers kept | 9,568 to 9,678 |
| The same without the stage timer | 9988 tok/s 10058 tok/s 10073 tok/s 10048 tok/s 10063 tok/s  |
| + the router on f16 tiles, gate and up in one launch (`d10d7ed2`): stage timer on / off (the full build) | 9,974 to 10,056 / 10,384 to 10,438 |

Right? 24 prompt lengths (150 to 1,990) against the engine's word-by-word reading: ours mean KL 0.021, median 0.017, worst 0.062, 23 of 24 top words (the last build 0.017, 0.013, 0.057, 22); ggml's 0.036, 0.026, 0.114, 22.
ggml rounds NVFP4 experts' inputs to 4 bits on RTX 50 cards (`ggml_cuda_mmq_get_prec_src1`); ours are 16-bit.

**No gain, each measured:** the mixers in pieces of 512 to 2,048; their inject rows apart; DeltaNet's scan with 8 rows a block (39 ms) or 512 threads; shared-memory rows a number apart in it; `attn_t.cuh`'s attention (52 ms against 20).
**A kernel can have 99 KB of shared memory** on this card, not the SM's 228.
**Left:** past 2,048 tokens (Qwen4's sparse attention) it still goes to ggml, also with experts in RAM, pictures, IQ experts and every other family. Compiles for every NVIDIA and AMD card in scope (Dec 23, 3 PM).
