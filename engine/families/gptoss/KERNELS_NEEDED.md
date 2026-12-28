# Kernels the shared library lacks for gpt-oss (flagged for the kernel library)

The step uses engine/kernels as it is: `k_hc_norm` (RMS norm, one copy), `k_wgemv_epi` (WE_STORE for q, k, v, the
attention output and the head), `k_router` (the router product), `k_attn` (decode attention in 32 parts) and, from
experts.cuh, `exp_group` / `exp_down_finish` / `WLane`. Nothing in engine/kernels was changed. Local versions of what
is missing are in `gpo_kernels.cuh`; each item below says what the library could add so the local copy can go.

## Confirmed in the library as it is

- **MXFP4 experts**: `T_MXFP4` is a library block type (engine/quant.h, wdot.cuh `Dq` form); the window product, the
  router and the experts' lane body read it with 8-bit activations. The tiny `base` model's experts are MXFP4 (gate, up,
  down) and match the numpy reference (README, Tests). NVFP4 per-expert scales (`ExpGuArgs::sc_g` etc.) pass through, but
  gpt-oss files with them are refused at bind (none known).
- **Expert biases**: not in the library. `ExpGuArgs` / `ExpDownArgs` have no bias; the experts kernels compute
  `silu(g) * u` with no clamp. Hence items 4-5.
- **Sliding window**: `k_attn` has no window bound, but its sparse-attention input (the QSA block list) is general: with
  blocks of one cell (`AttArgs::R = 1`) and `info = {1, L}`, a token attends to exactly the `L` listed cells in list
  order. `k_gpo_args` writes each token's list (positions `pos - n_swa + 1 .. pos`, as cells: the position, or the
  position mod the ring) once a window, shared by every sliding layer. Same sums as a dense span over those cells.
  Full layers use `k_attn` dense. 64-wide heads (`k_attn<64, ...>`) are a new instantiation (compile-checked here).

## Local kernels (gpo_kernels.cuh)

| # | Missing | Local kernel | What the library could add |
|---|---|---|---|
| 1 | Q/K/V biases and YaRN rotation in the attention prep (`k_attn_prep` has neither: it rotates with `fscale * pos * base^(-2i/n)`, no per-pair factors, no bias, and always runs q/k norms when given) | `k_gpo_prep`: bias, NeoX rotation with a per-pair frequency table passed by value (64 floats, YaRN factors folded in on the host), cos/sin x mscale, f16 / q8_0 cache store (`kv_put32`), cell = position or position mod ring | `AttnPrepArgs`: `bq/bk/bv`, `const float * inv_freq` (or by value), `ring`. Then flint, gemma3/4, llama 3.1 (rope_freqs) and qwen2 (biases) reuse it |
| 2 | Attention sinks in the combine (`k_attn_comb` has no extra score) | `k_gpo_comb`: M = max(parts, sink), den += e^(sink - M) | `AttCombArgs::sinks` (null: none). Flint and deepseek4 (A4 sinks) need it too |
| 3 | Router "top k, then softmax over the k" with a router bias (`k_router`: RT_SOFTMAX has no bias; RT_SIGMOID's bias only chooses) | `k_router` with `topk = 0` (product only, float input for float routers), then `k_gpo_pick` (bias, top k with ties to the lower id, softmax over the k). Mathematically equal to RT_SOFTMAX with renorm, except for the bias | `RouterMode RT_TOPK_SOFTMAX` with `RouterArgs::bias` added to the logits before the pick. Saves one launch a layer |
| 4 | Per-expert gate/up biases and the clamped SwiGLU-OAI (`x = min(g, 7)`, `y = clamp(u, -7, 7)`, `x sigma(1.702 x) (y + 1)`) | `k_gpo_gate_up<T>`: `k_exp_gate_up` with the biases added after the product (and its scale) and the activation swapped. No shared-expert slot (grid y = n x topk) | `ExpGuArgs`: `bias_g`, `bias_u` (+ stride) and an activation enum {SwiGLU, GeGLU, SwiGLU-OAI(alpha, limit), relu2, softcapped} matching `CpuExpertRecipe::Act`. Tier T variant too |
| 5 | Per-expert down bias | `k_gpo_down<T>`: `k_exp_down` with `yd = v * sc + bias_d[e][r]`, then the library's `exp_down_finish` | `ExpDownArgs::bias` (+ stride) |
| 6 | IO1 embedding rows read on the card from token ids | `k_gpo_embed` (as qwen35's `k_q35_embed`, qwen4exp's `k_embed`) | one `k_embed_rows` |
| 7 | StepArgs (int64 pos0) to the kernels' `n` / `pos[]` | `k_gpo_args` (also writes the window lists) | a library `Step` struct and adapter |
| 8 | A block output plus a bias added to the stream (the attention's out bias; the trace point must include the bias) | WE_STORE, then `k_gpo_add` (y += bias, X += y) | a `WE_INJECT_BIAS` epilogue (X += v + b[r]), traced variant storing v + b. Saves a launch a layer |

## Not done here (later work)

- Tier T (int8 tiles) for the window products and experts: the library has `k_wgemv_epi_t` / `k_exp_*_t`; local
  experts kernels 4-5 have no T variant yet, so this family runs tier P only.
- A hand-tuned fused step (PLAN.md lists gpt-oss among the most-used families).
- Experts in RAM: the core's CPU worker takes `CpuExpertRecipe{SwiGluOai, clamp 7, alpha 1.702, bias_gate/up/down}`;
  the family doesn't set it yet and refuses experts off the card.
- Prompt chunks: prefill_attn.cuh has no sinks / window / biases; prefill_moe.cuh no biases / OAI activation.
- Shapes the kernels fix: heads 64, 128 or 256 wide, at most 16 query heads a KV head (gpt-oss: 64 / 8 = 8), rotated
  size <= 128, at most 512 experts and 16 picked (gpt-oss-120b: 128 / 4), expert width a multiple of 32 (2880 = 90 x 32).
  gpt-oss-20b / 120b fit; HyperNova-60B is believed to share 120b's geometry (not checked: no real file opened here).
