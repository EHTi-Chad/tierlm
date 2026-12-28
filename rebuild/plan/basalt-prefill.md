# Reading a prompt: Basalt against tierlm (Dec 27, 2026, read from code; nothing timed)

Basalt `4e57c77`, tierlm `5631098`, by a helper of Claude's; not checked line by line. B = Basalt's `src/models/qwen4exp/`, Q = `engine/families/qwen4exp/q4x_engine.cu`, K = `engine/kernels/`.
Case: Qwen4 NVFP4, all on the 5090, 256K, f16. Basalt: 34.6 us a token (8,239 tokens), 48 us (50K). Ours by `5090-2026-12-24-prefill-short`: 9.0k, 11.4k, 12.6k tok/s at 500, 1,000 and 2,000 tokens, so about **20 ms fixed and 69 us a token**: bigger pieces alone save only 7 to 10 us. (Section 8 of `BASALT_METHODS.md` is out of date on experts.)

| Stage | Basalt | Ours | us a token now -> reach (estimate) |
|---|---|---|---|
| **Sparse attention past 2,048 tokens** | Scores for up to 4,096 queries at once, 8 neighbours walk the union of their blocks (`B/prefill/qsa.cpp:384-431`, `kernels/qsa_prompt_union.cu`) | **The reply kernels, 16 tokens at a time** (`Q:2762-2797`): about 20,480 launches for 8,192 tokens | not timed, perhaps 100 to 200 ms -> 2 to 4 |
| Experts | FP4 activations, tiles of 192 tokens x 128 rows by TMA, persistent blocks, SwiGLU at the end of the same kernel, grouping in one pass (`B/prefill/moe_fp4_tma.cuh`, `expert_fp4.cpp`) | f16, 128x32 tiles, gate and up written as floats and read again (`K/gemm_fp4.cuh`; `Q:2606, 3092-3140`), 256 blocks each scan all picks (`K/prefill_moe.cuh`) | 21 -> 8 to 10 in f16, 3 to 5 in FP4 |
| Mixers and norms | Two fused kernels, the experts' sum folded in, slices sized to the L2 (`B/prefill/kernels_body_hc.inc:242-580`) | 5 launches a mixer, float rows (`Q:2666-2701`, `K/prefill_hc.cuh`) | 16.5 -> 4 to 6 |
| DeltaNet scan and rest | One kernel, the recurrence on tensor cores, chunks of 16 (`B/kernels/cuda/gdn_prompt.cu`) | Separate launches, no tensor cores (`K/prefill_gdn.cuh`) | 12.5 -> 3 to 4 |
| Dense products | int8, one scale a row, several matrices a launch (`B/prefill/i8_gemm.cu`) | A scale every 32 numbers, float out (`K/gemm_q8.cuh`) | 17.5 -> 6 to 8 |
| Shared expert, sum | SwiGLU straight to int8 | Separate | 4.5 -> 2 |
| Attention to 2,048 | the same | `K/attn_r.cuh` | 2, already good |
| Host | Next piece's n-gram rows gathered while the card works; no head on earlier pieces; a memo of split words | Head on every piece (`Q:3155`), indexer keys and drafter taps of every token copied out (`Q:3250`), one embedding launch per 16 tokens (`Q:2731`) | part of the 20 ms |

**Build order:** 1 whole-piece sparse attention (time a prompt past 2,048 first: no 5090 record of one); 2 experts in f16, then FP4 as a switch (`K/gemm_nv4.cu` exists); 3 mixers; 4 DeltaNet; 5 dense products; 6 limits and memory, then pieces of 8,192 and 16,384; 7 host. Steps 1 to 6 in f16 by estimate 30 to 40 us: about level with Basalt. Clearly past it probably needs FP4.
**What blocks bigger pieces:** `pf_cap` clamps at 4,096 (`Q:2388`); `k_pf_swiglu_f16` (`Q:2611`) and `k_moe_swiglu` (`Q:3136`) launch tokens x 8 rows, 65,536 at 8,192, one over CUDA's limit; `pf_sparse` and `pf_inputs` go by 16; memory about 0.5 MB a token (`pf_alloc`, `Q:2396`), nothing shared between halves; the loan (`prompt_range`) only works with experts in RAM; check `gp` and `gemm_cut`.
**Where Basalt is less exact:** FP4 activations (its own KLD 0.0611 against 0.0537; ours 0.041 against 0.022, with a scale per 8, theirs per 16), BF16 rows, one scale a token, DeltaNet in TF32/BF16.
**Don't repeat:** mixers in slices of 512 to 2,048, inject rows apart, more or smaller blocks in the DeltaNet scan, `attn_t.cuh`.
