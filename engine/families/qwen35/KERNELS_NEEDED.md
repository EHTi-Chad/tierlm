# Kernels the shared library lacks for qwen35 / qwen35moe / qwen3next (flagged for the kernel library)

The step uses engine/kernels as it is: k_hc_norm, k_wgemv_epi (STORE, CONV, INJECT), k_gdn, k_gdn_conv_commit,
k_attn_prep, k_attn, k_attn_comb, k_router, k_exp_gate_up and k_exp_down. Nothing in engine/kernels was changed. This
list covers what the library has no block for, and where this folder works around it. Items 1-4 are copies the qwen4exp
family also carries. Items 5-8 matter for real files. Items 9-11 are later work.

The maths needed no new variant:
- DeltaNet gating: the gated norm takes silu(z) for these families and sigmoid(z) for qwen4exp. `GdnArgs::sig_gate`
  already covers both.
- L2 norm of q and k: ggml computes `rms_norm(x, eps/S) / sqrt(S)`. That equals x / sqrt(sum x^2 + eps), which is what
  k_gdn computes.
- Value-head order: tiled for qwen35, grouped for qwen3next. `GdnArgs::grouped` covers both.
- Gated attention: the per-head [q | gate] rows, per-head QK RMS norm, partial NeoX rotation (64 of 256) and the
  sigmoid(gate) output are all in k_attn_prep / k_attn_comb.

| # | Missing | Workaround here | What the library could add |
|---|---|---|---|
| 1 | IO1: the embedding row read on the card from a token id | `k_q35_embed` (q35_kernels.cuh). qwen4exp has its own `k_embed` | one `k_embed_rows` (any GGUF format, scale, n columns) |
| 2 | StepArgs (int64 pos0) to the kernels' int `n` / `pos[]` / `n_keep` | `k_q35_args`. qwen4exp has `k_args` | a library `Step` struct and adapter, since every family writes one |
| 3 | Plain residual add (one stream copy) | WE_INJECT and k_exp_down's add with HC = 1 and a multiplier vector of 1.0 (`Step::one`) | a `WE_ADD` epilogue and an add mode in k_exp_down: one load fewer, no vector |
| 4 | Dense SwiGLU FFN (qwen35 dense; every plain family) | k_exp_gate_up / k_exp_down with topk = 0, so the shared slot alone is the FFN. Exact, but grid F/32 x 1 and no row tiling. Float weights (F16/BF16/F32 dense files) instantiate these kernels in a way the library's checks didn't; tests/compile_check.cu adds them | a gate+up product with a `silu(g) * u -> 8-bit` epilogue (`WE_SWIGLU_A8`), then the down product with WE_ADD. Tier T friendly; GeGLU variant for Gemma |
| 5 | A shared expert of another type or width than the routed experts (e.g. Unsloth UD files: shared Q8_0, routed Q4_K) | three more launches: products, `k_q35_swiglu_q` (silu * up to 8-bit), down product. Then `k_q35_ffn_add` (sigmoid gate, add to the stream). qwen4exp has the same pieces (`k_swiglu_quant`, `k_add_inject`) | the shared slot with its own type and width in k_exp_*, or library `k_swiglu_a8` + `k_gated_add` |
| 6 | The router's shared-gate row in another type than the router (F16 row, F32 router) | a separate 1-row product on the 8-bit input | `RouterArgs::wg_type` (float types: read with the float input) |
| 7 | Qwen3-Next `ssm_ba`: beta and alpha interleaved per key head | 2 x Hk row segments (Hk = 16 gives 32 segments: 8 small launches a layer) | k_gdn reading the per-key-head layout, or a load-time row permutation of ssm_ba (repack 2b) into [beta Hv \| alpha Hv]: one segment |
| 8 | Older Qwen3-Next `ssm_in`: q, k, v and z interleaved per key head | refused at bind; the old path runs such files | a load-time row permutation into [q \| k \| v \| z]. WE_CONV convolves rows < cd of a segment in order, so the convolved rows must come first |
| 9 | P2 M-RoPE for image positions (3 positions a token, interleaved sections) | text only. With the three parts equal, M-RoPE is plain NeoX (what k_attn_prep does). The hook sends image steps to ggml | a k_attn_prep variant reading [3][n] positions and the section bounds |
| 10 | 8-bit (q8_0) context memory for these families | f16 only (the hook requires an f16 cache, as qwen4exp does) | none: k_attn_prep / k_attn take KV_Q8_0 already. Family work only |
| 11 | Prompt chunks (record_prompt) | prompts go through 16-token windows | prefill_attn / prefill_gdn / prefill_moe exist. Wiring them is family work |

Shapes the library fixes: DeltaNet heads exactly 128 wide (kGdnS), attention heads 128 or 256, at most 16 query heads
a KV head, at most 512 experts and 16 picked, expert widths multiples of 32. The engine checks them at create and
refuses with the reason, so the old path keeps such a file. The released Qwen3.5 / 3.6 / Next files are believed to fit
(heads 128 / 256 wide). That is not checked against real files here: no real file was opened on this box.
