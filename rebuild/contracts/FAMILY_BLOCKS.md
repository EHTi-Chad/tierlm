# FAMILY_BLOCKS: what each supported architecture is made of

Agent B, compartment 1. Read from src/model.cpp (hparams 921-1588, `bind_layer` 3063-3390, `attn_*` 4405-4922,
`ffn_block` 5024-5489, `build` 5667-6336, `ink_layers` 6380-6690, `build_dsv4` 6692-7001, `build_mtp` 7017-7102),
src/encoder.cpp, src/vision.cpp, src/dflash.*. The "usual files" column is not in the code: it is from README.md's
tested files and the usual Hugging Face uploads, and says which weight formats the kernels must read for that family.

Block ids refer to the catalogue at the end. "opt" = present when the file has the tensor or key.

## Per architecture

### llama (Llama 2/3.x, Mistral, Mixtral, TinyLlama)
- Attention: A1 GQA, full causal. RoPE P1 adjacent pairs (`rope_neox = false`), Llama 3.1 frequency factors from the
  `rope_freqs` tensor, linear scaling, YaRN factors (general path, 963-990). No QK norm, no biases.
- FFN: F1 SwiGLU dense. Mixtral: M1 softmax-then-top-k, renormalised (`expert_renorm` true for llama), M2; experts must
  be stacked tensors (old split-expert Mixtral GGUFs refused, 3368).
- Norms: N1 RMSNorm pre-norm. Tied embeddings handled (output = tok_embd when absent).
- Usual files: Q4_K_M, Q5_K_M, Q6_K, Q8_0, IQ4_XS; Q4_0 older. SentencePiece or Llama 3 BPE.

### qwen2 (Qwen2 / 2.5)
- As llama with NeoX RoPE and Q/K/V biases (`qkv_bias`). Dense SwiGLU. Usual: Q4_K_M, Q8_0.

### qwen3 (dense)
- A1 with per-head QK RMSNorm (N3), NeoX, head size independent of width. Dense SwiGLU. Usual: Q4_K_M ... Q8_0, BF16.

### qwen3moe (Qwen3-30B-A3B, 235B-A22B)
- qwen3 attention + M1 softmax-first top-k, renormalised (`expert_weights_norm` key may switch it), M2, no shared expert.
- Usual: Q3_K_M (tested), Q4_K_M, UD-Q4_K_XL (Q4_K/Q5_K/Q6_K/Q8_0 mix).

### olmoe (OLMoE-1B-7B)
- A1 with QK RMSNorm over the full width (N1 on q and k before the head split), NeoX. M1 softmax-first, **not**
  renormalised. Usual: Q4_K_M (tested).

### qwen35 (Qwen3.5 / 3.6 / 3.8 dense, e.g. Qwen3.6-27B, Qwen3.8-27B)
- Mixer, 3 of 4 layers (`recurrent_layers` or `full_attention_interval`): R2 Gated DeltaNet: projection to q|k|v (+ z
  gate), R1 causal conv (width `ssm.conv_kernel`, 4) + SiLU, L2 norm of q and k (N5), decay `-exp(A_log) *
  softplus(alpha + dt_bias)`, beta = sigmoid, value heads tiled over key heads, then N4 gated RMSNorm `rms(out) * w *
  silu(z)`, output projection. Joined projections in newer files (`wqkv_z`, `ssm_beta_alpha`).
- Attention, every 4th layer: A1 gated (`attn_q` gives query and a sigmoid output gate per head), per-head QK norm,
  partial RoPE (n_rot 64 of 256) with M-RoPE sections P2 (images: 3-part positions), NeoX.
- FFN: F1 SwiGLU dense. Extras: X4 MTP block (`nextn_predict_layers`, after the real layers), mmproj vision E2.
- Usual: Q4_K_M, Q6_K, Q8_0, UD-Q3_K_XL, UD-Q8_K_L (tested); BF16.

### qwen35moe (Qwen3.5 / 3.6 MoE, e.g. Qwen3.6-35B-A3B)
- qwen35 mixer and attention + M1 softmax top-8 renormalised, M2 (often `ffn_gate_up_exps` joined), M3 shared expert
  with sigmoid gate (`ffn_gate_inp_shexp`). X4 MTP, E2 vision.
- Usual: Q4_K_M, Q6_K, Q8_0, UD-Q3_K_XL (tested); UD-Q4_K_XL.

### qwen3next (Qwen3-Next / Qwen3-Coder-Next 80B-A3B)
- qwen35moe maths stored differently: value heads grouped by key head (`v_grouped`: key heads repeated in place),
  beta/alpha interleaved per key head (`ssm_ba`), older files with q/k/v/z interleaved (`ssm_in`). No M-RoPE.
- Usual: Q4_K_M, UD-Q4_K_XL, Q8_0.

### qwen4exp (Qwen4-35B-A3B, Qwen3.8 Flash-Next 80B-class)
- qwen35moe + four extras:
  - S1 hyper-connections (`hc` = 4 copies of the width): before each block, N1 per copy, low-rank mixing weights
    `sigmoid(up(silu(down(normed)/HC)))`, block input = weighted mean of copies; after the block each copy gets the
    output times `2 sigmoid(inject(normed)/HC)`; last mixer before the head (no inject). Newer files join down+inject.
  - X1 per-layer n-gram embedding (PLE) on `ple.layers`: hashed 2- and 3-gram rows of one big table (`ple_dim` per
    row, FP8 E4M3 with one scale in NVIDIA's file), keys per copy, value gated by `sign(g) sqrt|g|` sigmoid, N1, R1
    dilated causal conv (taps `ngram_size` apart) + SiLU, added back.
  - A2a QSA sparse attention: past `qsa_budget` tokens each query attends to the top blocks (`compress_ratios` tokens a
    block) ranked by an indexer (`qsa_heads` x `qsa_dim`, one key head, block keys = normed mean of the block's keys,
    rotated to the block's first position, score = sum over heads of relu(q.k)/sqrt(dim)).
  - DeltaNet output gate sigmoid(z) (not silu).
- Drafting: X4 MTP (own stream mixers, own last mixer), X5 DFlash 2 drafter (separate safetensors model reading taps
  from 3 layers' attention input).
- Usual: NVFP4 GGUF from NVIDIA (experts NVFP4 + per-expert scale, attention/shared/hc/head BF16 -> Q8_0 by
  `bf16_q8`, n-gram table F8_E4M3), UD-Q4_K_XL, UD-Q8_K_XL, Q4_K_M, UD-IQ3_XXS (Flash-Next).

### flint (Flint 40B-A2.5B)
- A1 with per-head QK norm; sliding-window layers (Hugging Face default pattern) with opt sinks; **only sliding layers
  rotate** (`rope_pattern`), full-attention layers NoPE (P4).
- MoE: M1 sigmoid scores (`expert_gating_func` 1 = softmax instead), top-k, renorm by key; first
  `leading_dense_block_count` layers F1 dense; M3 opt shared expert.
- Usual: not tested on real files yet (README); expect Q4_K_M / Q8_0.

### gpt-oss (20b, 120b, HyperNova-60B)
- A1 GQA with Q/K/V biases and output bias, A1 sinks (one learned score per head), alternating sliding window (128) and
  full layers (`sliding_window_pattern`, default every other), YaRN computed without rounding ("truncate": false),
  rings for sliding layers.
- MoE: M1 top-k first then softmax over the picked (`expert_softmax_first` false), no renorm, router bias; M2 with
  per-expert biases on gate/up/down (`add_id`); F3 clamped SwiGLU-OAI (`(clamp(up)+1) * g * sigmoid(1.702 g)`,
  g = min(gate, 7)).
- Usual: MXFP4 experts with BF16/Q8_0 rest (tested); harmony chat format.

### deepseek2 (DeepSeek V2/V3/R1/V3.1, Kimi K2.x, Moonlight, GLM-4.7-Flash)
- A3 MLA: opt query compression (`q_lora`: q_a -> N1 -> q_b), compressed KV (`kv_lora`, N1) + shared rotated key
  (`n_rot`, adjacent-pair RoPE, YaRN mscale squared in the scale); attention runs in the compressed space (cache holds
  kv_lora + n_rot per token, one "head"); per-head k_b/v_b rearranged at load when stored transposed or as one
  `attn_kv_b` (2b repack).
- MoE: first `leading_dense_block_count` layers F1 dense; M1 softmax (V2) or sigmoid + choosing bias
  (`exp_probs_b`, V3), grouped routing (`expert_group_count`/`_used_count`, group score = sum of top 2 (V3) or max (V2)),
  renorm by key, `expert_weights_scale`; M3 shared experts.
- Usual: Q4_K_M, UD-Q2_K_XL / UD-IQ1/IQ2 for the 600 GB class (needs the SSD tier); Moonlight Q4_K_M tested.

### deepseek4 (DeepSeek V4 Flash)
- S2 hyper-connections, 4 streams, mixing matrix made doubly stochastic by Sinkhorn (`sinkhorn_iterations`), pre/post
  weights from the streams; last stream mixer before the head.
- A4 attention: one key/value head that is both K and V (MQA), learned sink per head, q_lora, partial interleaved RoPE
  on the last n_rot dims (undone on the output), grouped low-rank output projection (`output_group_count` x
  `output_lora_rank`); each token sees the last `sliding_window` tokens (ring) plus compressed entries of the past:
  per layer ratio 0 (none), 4 (CSA: overlapping windows compressed with a gate and positional bias, an indexer picks
  `indexer.top_k` of them: A2c) or 128 (HCA: all entries). Compressed layers rotate with their own base and YaRN.
- MoE: sqrt(softplus) scores, first `hash_layer_count` layers routed by a token -> experts table (`tid2eid`), renorm by
  key; F5 SwiGLU with clamped inputs per layer (experts and shared expert separately); M3 shared expert.
- Graph built every step today (inputs depend on the position); one conversation only.
- Usual: UD-IQ3_XXS (tested, ~96 GB, SSD tier), Q4_K_M.

### gemma3 (gemma-3-1b ... 27b-it, text)
- A1 GQA with per-head QK norm, NeoX, 5 sliding (own base `freq_base_swa`, unscaled) : 1 full (file base + linear
  scaling); scale 1/sqrt(query_pre_attn_scalar) (27B: n_embd/n_head); opt attention softcap.
- S0 with sandwich norms (N1 after attention and after FFN, before the add); embedding scaled by sqrt(n_embd).
- FFN: F1 GeGLU (tanh GELU). Head: final softcap. Rings for sliding layers.
- Usual: Q4_K_M (tested), Q8_0, QAT Q4_0.

### gemma4 (E2B, E4B, 26B-A4B, 31B, text)
- A1 variant (`attn_gemma4`): per-layer head size, key/value heads and rotated size (sliding vs full differ), per-head
  QK norm, V normed without weight, full layers without V projection use K (before its norm), scale 1, full layers use
  proportional RoPE factors (`rope_freqs`), sliding layers own base; layers from `kv_from` share the cache of the last
  earlier layer of their kind (no cache of their own).
- S0 sandwich norms + per-layer output scale; embedding scaled; final softcap.
- FFN: F1 GeGLU. 26B-A4B: M5 dense MLP and experts side by side on differently normed inputs (router input normed
  without weight, times `ffn_gate_inp.scale` and 1/sqrt(width)), M1 softmax renormalised, per-expert output scale.
- E2B/E4B: X2 per-layer inputs (token table rows + projection of the embedding, normed, mixed per layer through a gate
  and projection).
- Usual: Q4_K_M (E4B tested), UD-Q4_K_M (26B tested).

### inkling2, inkling2_loop (Inkling 2, Inkling 2 Mini)
- A5 attention without RoPE: per-head query scale and clip to a length (qk clip), keys clipped, values normed, a
  relative-position bias read from each token's own relative states (projected on a table of distances, clipped), a
  sink score per head, output gated by sigmoid of the input; full layers scale queries by
  `1 + log_alpha log(max(1, (pos+1)/log_floor))`; separate q/k/v input norms on full layers.
- R1 short causal convs on keys and values (full layers: plus per-token taps per kv head) and on both blocks' outputs,
  each with its input added back and scaled.
- S4/A6 depth attention instead of a residual: each layer reads the earlier blocks' outputs (a block = `res_block`
  layers) mixed by attention with learned queries.
- MoE: M1 sigmoid scores, choosing bias, renorm then scale; F4 softcapped SwiGLU (gate capped at situ_beta, up at
  situ_lbeta). Logits capped; padded vocabulary dropped.
- X3 loop: layers [loop_lo, loop_hi) run `loop_passes` times, each later pass with its own caches, with messages from
  the previous pass mixed into q/k/v/expert inputs through low-rank gates. Two GGUF layouts (visit-numbered or not).
- Many tensors packed at load (2b) for fewer launches. Sliding-window layers use rings.
- Usual: UD-Q8_K_XL (tested), BF16, NVFP4 experts with scales.

### sensenova_loop (SenseNova-Loop-9B)
- qwen35 (dense hybrid: R2 DeltaNet + A1 gated attention + F1 SwiGLU) + X3 loop (plain: each later pass its own caches,
  no message gates) + S2 mHC on layers [mhc_lo, mhc_hi): 2 streams, router over the normed streams gives pre (sigmoid,
  times pre_scale), post (2 sigmoid) and a mixing matrix (Sinkhorn, or identity when `fixed_identity`); streams averaged
  back after the range. X4 MTP block. File counts visits; tensors renamed at load.
- Usual: Q8_0, BF16, Q4_K_M (tested).

### nemotron_h_moe (Nemotron 3.5, Bolt 74B-A9B)
- Each block is one thing behind one norm (kind from shapes): R3 Mamba-2 mixer (one projection to z | x,B,C | dt;
  R1 conv with bias + SiLU; state `state * exp(dt A) + dt x (outer) B`, `y = state.C + D x`, groups of B/C; y * silu(z);
  N4 grouped RMSNorm), A1 attention with no positions (P4), or MoE.
- MoE: M4 LatentMoE (experts at `moe_latent_size` between a down and an up projection), M1 sigmoid + choosing bias,
  renorm by key, F2 relu² experts (no gate), per-layer expert counts and experts-per-token, M3 relu² shared expert.
  NVFP4 files keep scales beside ssm_in/ssm_out.
- Usual: Q4_K_M / Q8_0 (Bolt tested), NVFP4.

### nemochonk (Mistral NemoChonk)
- S3 fixed-weight streams (`hyper_connection.count`): each part reads a weighted sum of streams (N1), writes its output
  to each with its own weight, each keeping a share (diagonal retention).
- Mixer: R2 GDP = Gated DeltaNet with `gdp_updates` delta-rule steps a token (own key/value/strength each, decay on
  the first, query after the last), values `gdp_vdim` wide padded to the key width; or A2b sparse MQA (one KV head,
  no positions, at most `nc_topk` earlier tokens picked by an indexer: LayerNorm-with-bias queries and keys, score =
  sum over heads w[h] relu(q.k)).
- FFN per layer: '-' F2 dense relu²-clamped (`relu(c tanh(x/c))^2`, c = 16), 'E' M4 latent experts (read of the
  streams taken at the block's start, N1) + M3 shared expert, or none. N2 LayerNorm in the indexer.
- Usual: not public widely yet; expect Q4_K_M / Q8_0 / BF16.

### bert, nomic-bert (embedding models, beside a chat model)
- E1: bidirectional attention, LayerNorm (N2, post-norm), BERT: absolute position table + exact GELU FFN; nomic: NeoX
  RoPE + SwiGLU; pooling mean / CLS / last. Usual: F16, Q8_0.

### mmproj (qwen3vl_merger: Qwen3.5/3.6, Qwen3.8 Flash-Next, Qwen4 images)
- E2 ViT: patch embedding (as a product), learned 48x48 position table resampled bilinearly, 2D RoPE (vision mode),
  LayerNorm, attention over the whole image (flash for big images), tanh-GELU MLP written out exactly; merger: N2,
  2x2 patches joined, MLP (exact GELU). Usual: F16, BF16, Q8_0.

## The block catalogue (minimal set that covers every family)

| Id | Block | Variants it must take | Families |
|---|---|---|---|
| IO1 | token embedding row | scale, norm after, image words replacing tokens | all |
| IO2 | final norm + output head | tied, softcap, padded vocab dropped, rows for n_logits | all |
| N1 | RMSNorm | with/without weight, per copy (hc), fused with the next product's activation quantize | all |
| N2 | LayerNorm (with bias) | | bert, nomic, nemochonk indexer, ViT |
| N3 | per-head RMSNorm (QK norm) | per head, over full width (olmoe) | qwen3*, qwen35*, qwen4exp, flint, gemma*, olmoe |
| N4 | gated RMSNorm | gate silu or sigmoid; per head or per group | qwen35*, qwen3next, qwen4exp, sensenova, nemotron, nemochonk |
| N5 | L2 norm (q, k of DeltaNet; written as RMS with eps/S) | | qwen35*, qwen3next, qwen4exp, sensenova, nemochonk |
| P1 | RoPE | NeoX / adjacent pairs; partial (n_rot < hd); per-dim factors (Llama 3.1, YaRN, proportional); attn factor; own base per layer kind | most |
| P2 | M-RoPE | 3-part interleaved sections (images) | qwen35*, qwen4exp |
| P3 | RoPE on the last dims, undone on output | | deepseek4 |
| A1 | GQA attention over a CacheView | QKV/output biases, sigmoid output gate, sinks, attention softcap, scale override, sliding window via ring, V norm, K-as-V, shared earlier-layer cache, per-layer head counts/sizes, quantized KV, split KV in RAM (pieces), several conversations by cells | llama ... gemma4, gpt-oss, flint, nemotron attention, MTP |
| A2 | indexer + top-k sparse attention | a: blocks (QSA, with budget), b: tokens (nemochonk), c: compressed entries (deepseek4 CSA) | qwen4exp, nemochonk, deepseek4 |
| A3 | MLA latent attention | q_lora on/off | deepseek2 |
| A4 | window + compressed-memory attention, grouped low-rank output | CSA/HCA/none per layer | deepseek4 |
| A5 | Inkling attention | relative bias, clips, log scale, sinks, gate | inkling2 |
| A6 | depth attention (residual over blocks) | | inkling2 |
| R1 | short causal conv with kept inputs | width 2-4, dilated (PLE), with bias, per-token taps, undo copies | qwen35*, qwen3next, qwen4exp, sensenova, nemotron, nemochonk, inkling2 |
| R2 | Gated DeltaNet | v tiled or grouped, sigmoid/silu gate, multi-update (GDP), v narrower than k, undo states | qwen35*, qwen3next, qwen4exp, sensenova, nemochonk |
| R3 | Mamba-2 SSM | groups, D skip, undo states | nemotron |
| F1 | dense gated FFN | SwiGLU, GeGLU (tanh) | most |
| F2 | relu² FFN | tanh clamp | nemotron, nemochonk |
| F3 | SwiGLU-OAI clamped with biases | | gpt-oss |
| F4 | softcapped SwiGLU | | inkling2 |
| F5 | input-clamped SwiGLU | per layer | deepseek4 |
| M1 | router | score: softmax / sigmoid / sqrt-softplus; choosing bias; groups; softmax before or after top-k; renorm; scale; hash table; hot-only bias | every MoE |
| M2 | routed experts over ExpertLayer | gate_up joined or apart, per-expert scales (NVFP4), per-expert biases, activation F1-F5, slot_of map, mailbox post/wait | every MoE |
| M3 | shared expert | sigmoid gate opt; relu² | qwen35moe, qwen3next, qwen4exp, deepseek*, nemotron, nemochonk, flint opt |
| M4 | latent projection around experts | | nemotron, nemochonk |
| M5 | dense MLP beside experts | own norms | gemma4 26B |
| S1 | low-rank hyper-connection mixer | joined down+inject, prescaled norm | qwen4exp |
| S2 | Sinkhorn stream mixer | 2 or 4 streams, fixed identity | deepseek4, sensenova |
| S3 | fixed-weight streams | | nemochonk |
| X1 | n-gram embedding (PLE) | FP8 table + scale, table on SSD | qwen4exp |
| X2 | per-layer inputs (Gemma) | | gemma4 E2B/E4B |
| X3 | loop over layers | per-pass caches; message gates (inkling); fewer passes when drafting | inkling2(_loop), sensenova |
| X4 | MTP draft block | plain or with stream mixers; MoE inside for MoE models | qwen35*, qwen3next, qwen4exp, sensenova |
| X5 | DFlash drafter | separate model, taps from the target | qwen4exp |
| E1 | bidirectional encoder layer + pooling | | bert, nomic-bert |
| E2 | ViT + merger | | mmproj |

That is 39 blocks. Without the three single-family attention blocks (A4, A5, A6), the Inkling/DeepSeek-V4-only
activations (F4, F5) and the encoders (E1, E2), 32 blocks cover the other 17 text architectures.

## Which families share most

| Group | Archs | Shared blocks | Note |
|---|---|---|---|
| Plain transformers | llama, qwen2, qwen3, qwen3moe, olmoe, flint, gemma3 | IO1-2, N1, N3, P1, A1, F1, M1-M2 | One recipe with switches (biases, QK-norm kind, sandwich norms, GeGLU, NoPE layers, dense lead layers). Cheapest to port: one family file. |
| Qwen hybrids | qwen35, qwen35moe, qwen3next, qwen4exp, sensenova_loop | + P2, A1 gated, R1, R2, N4, M3, X4 | qwen4exp = qwen35moe + S1 + X1 + A2a. **The Qwen4 hand-tuned step (compartment 4) and this group share R2, A1-gated, M2, M3: build those blocks once, in compartment 4, and let 9 reuse them.** |
| MoE routers | every MoE | M1 (one kernel with a variant struct), M2 | The router variants are data (score fn, bias, groups, order, renorm, scale); one kernel. |
| Sliding-window rings | gemma3, gemma4, gpt-oss, flint, inkling2 | A1 with ring CacheSpec | Ring = CacheSpec::Ring; the kernel takes `ring_rows`. |
| Sparse-by-indexer | qwen4exp (blocks), nemochonk (tokens), deepseek4 (entries) | A2 | One indexer-scoring kernel (relu(q.k) weighted over heads) + top-k; the selection unit differs. |
| Stream mixers | qwen4exp (S1), deepseek4 / sensenova (S2), nemochonk (S3) | | Three different maths; share only the "streams as [E, S, n]" layout and N1 per copy. |
| Recurrent | qwen hybrids, nemochonk (R2), nemotron (R3) | R1, N4, undo copies | R2 GDP is R2 with U updates per token. |
| Singletons | deepseek2 (A3), deepseek4 (A4, S2, F5, hash routing), inkling2 (A5, A6, F4, X3 gates), gemma4 (per-layer geometry, shared KV, M5, X2) | | Most work per user; port last, keep ggml path as fallback longest. |

Order this suggests for compartment 9 after compartment 4's Qwen4 step: plain transformers (one recipe, 7 archs),
qwen35/qwen35moe/qwen3next/sensenova (reuse 4's blocks), gpt-oss, gemma3/gemma4, nemotron, deepseek2, flint,
nemochonk, deepseek4, inkling2; encoders and ViT whenever, since they are small and separate.
