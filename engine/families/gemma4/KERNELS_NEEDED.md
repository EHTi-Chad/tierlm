# Kernels the shared library lacks for gemma4 (flagged for the kernel library)

The step uses engine/kernels as it is: k_hc_norm, k_wgemv_epi (STORE), k_attn (128 / 256-wide heads, dense and pick
list), k_attn_comb, k_router (softmax, renormalised), k_exp_down. Nothing in engine/kernels was changed. The family's
own kernels are in g4_kernels.cuh; each row below says what it stands in for.

Needed no new kernel:
- Each expert's output scale (`ffn_down_exps.scale`, the cause of the Gemma 4 crash fixed in fc0c735): k_exp_down's
  per-expert scale `ExpDownArgs::sc` (made for NVFP4 files) takes it. The pick's output is `(down . act) * scale` times
  its weight; ggml multiplies the weight by the scale first. Same numbers to one float rounding.
- Scale 1 attention, K-as-V: `AttArgs::scale = 1`; the prep kernel reads the raw key projection as the value input.
- The router's input (rms(x) * ffn_gate_inp.scale / sqrt(E)): a norm output with a weight and a constant (k_g4_norm3).

| # | Missing | Here | What the library could add |
|---|---|---|---|
| 1 | **GeGLU (tanh) in the experts' gate/up kernel** (26B experts, every dense Gemma MLP) | `k_g4_exp_gate_up<T>`: experts.cuh's `k_exp_gate_up` body with `gelu(g) * u` in place of `silu(g) * u` (same grouping, products, 8-bit store; library helpers `exp_group`, `WLane`, `wreduce`, `a8_put`) | an activation field in `ExpGuArgs` (SwiGLU / GeGLU / SwiGLU-OAI / relu²), tier T `k_exp_gate_up_t` too. Tier T is not done here |
| 2 | **Final logit softcap** `cap * tanh(x / cap)` | `k_g4_softcap` after the head product (one launch over the vocabulary) | a `WE_CAP` epilogue in k_wgemv_epi (the head product writes capped logits): no extra pass over 262,144 logits a token |
| 3 | Attention prep for Gemma 4: values RMS-normed without a weight, keys as values, per-pair rotation factors (`rope_freqs`: proportional RoPE on full layers), the cache cell apart from the position (ring: `pos % ring`), heads up to 512 | `k_g4_attn_prep` (hd threads, up to 512). `k_attn_prep` rotates with the cell number as the position and has no v norm / factors | `AttnPrepArgs`: `v_norm` flag, `ff` pointer, `ring` modulus, 512 threads |
| 4 | **Decode attention for 512-wide heads** (full layers of E2B / E4B / 26B / 31B) | `k_g4_attn<512>`: the library's scheme (same span split, pick lists, running max/sum), 2 output numbers a thread, parts written as two 256-wide halves so the library's `k_attn_comb` combines them unchanged | `k_attn<512>` (and `k_attn_comb` with hd > 256 threads looping) |
| 5 | Sliding window in decode attention | `k_g4_args` writes each token's last n_swa positions as ascending ring cells once a step; `k_attn` reads them as its QSA pick list with R = 1 (no change to k_attn). Costs a list of 16 x n_swa ints and one indirection a key | a `win` / `ring` pair in `AttArgs`: span = max(0, pos - win + 1) .. pos, cell = p % ring, no list |
| 6 | Gemma's sandwich: a block's output RMS-normed (with weight) before the residual add; the MoE layer's two normed paths summed and normed again; the layer's output scale | `k_g4_post` (one launch: up to three block sums, the add, the scale, the trace point, the new stream's 8-bit copy) | a library "normed add" kernel (`k_norm_add`), or a WE_STORE + this. An epilogue can't do it: the norm needs the whole row |
| 7 | Several norms of one stream (26B: MLP, router, experts inputs) | `k_g4_norm3` (one sum of squares, three outputs) | `k_hc_norm` with up to 3 weight/scale/output sets |
| 8 | IO1 embedding row by token id, times a scale, with an 8-bit copy | `k_g4_embed`. qwen35 / qwen4exp carry their own | one `k_embed_rows` (any format, scale, optional 8-bit output) |
| 9 | X2 per-layer inputs (E2B / E4B) | `k_g4_ple_in` (per layer: norm of the projection's part + table row x sqrt(P), x 1/sqrt 2), `k_g4_gelu_mul_q` (gelu(gate) x row -> 8-bit), two WE_STORE products, `k_g4_post` | a GeGLU-with-side-input epilogue (`WE_GELU_MUL_A8`) would fold `k_g4_gelu_mul_q` into the gate product |
| 10 | StepArgs to the kernels' `n` / `pos[]` | `k_g4_args` (also the sliding lists) | a library `Step` and adapter (qwen35 item 2) |
| 11 | Dense MLP | the experts kernels with the shared slot alone (topk 0), as qwen35 does: exact, grid F/32 x 1 | a gate+up product with a GeGLU-to-8-bit epilogue, then the down product (qwen35 item 4) |

Shapes the engine checks at create (it refuses with the reason, and the old path keeps the file): width a multiple of
256, heads 128 / 256 / 512 wide, at most 16 query heads a KV head, MLP / expert / per-layer widths multiples of 32, at most
512 experts and 16 picked, f16 cache. The released Gemma 4 files are believed to fit (E2B: width 1536, heads 256 / 512,
per-layer 256; E4B 2560; 26B-A4B 2816 with 128 experts, 8 picked; 31B 5376). Not checked against real files here: no
real file was opened on this box.
