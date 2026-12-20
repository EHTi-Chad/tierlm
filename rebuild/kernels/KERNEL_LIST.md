# Kernels compartment 3 must build for Qwen4 (qwen4exp)

Agent C, 2026-12-19. Tiers as PLAN.md: **P** portable (dp4a / v_dot4, FP16; every card), **T** tensor-core tuned
(mma.sync on NVIDIA, WMMA on RDNA3/4), **B** Blackwell sm_120 (TMA, PDL, clusters, FP4/FP8 MMA). "Window" = the k tokens
of a check (1 for plain decode, up to 16). Every kernel takes the window width as data in device memory, not as an
argument, so one captured graph per width serves every step.

## Two findings that shape the list

1. **Tensor cores matter for checks, not for plain decode, and every target card has a usable kind.** At one token
   every product is bandwidth-bound and dp4a is enough. At 4-8 tokens a dp4a product re-decodes each weight per column
   and becomes ALU-bound. Int8 MMA exists on all targets (sm_75 m8n8k16, sm_80+ m16n8k32 / m16n8k16, RDNA3/4 WMMA
   iu8 16x16x16), and every weight format here decodes **exactly** to int8 per scale group: NVFP4's doubled E2M1 codes
   are the integers -12..12 (engine/quant.h's own table), Q8_0 is int8, K-quants and IQ4 give small integers with a
   per-16/32 scale applied after the group's integer dot. So the T tier is the same idea everywhere; B adds TMA and the
   hardware E2M1 -> f16 convert (sm_120a).
2. **Do not run decode as NVFP4 x NVFP4 (W4A4) on Blackwell's FP4 MMA.** Basalt measured W4A4 decode at KLD 0.107
   against 0.072 with 16-bit activations (R: Basalt docs/precision/qwen4-35b-a3b.md "Activations") and keeps A16 for
   decode; FP4 activations only pay for prompts of 1,024+ tokens. 8-bit activations measure the same as 16-bit there
   (KLD 0.0713 vs 0.0708, R), so A8 (q8_1-style) stays the decode default and is the bit-stable choice across P and T.

NVFP4's block-scaled FP4 MMA needs the arch-specific target `sm_120a` (CUDA 12.8 supports it); build that as its own
fatbin entry next to `sm_120`.

## The list

Types: "all dense" = F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K..Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4, plus the
IQ1/IQ2/IQ3 families and Q2_0 (READMEs test UD-IQ3_XXS; Basalt's MTP experts are Q2_0). Starting points: **E** =
engine/ folder (wdot.cuh, quant.h), **F** = ggml-fork token engine (src/ggml-cuda/tlm-engine.cu in EHTi-Chad/ggml at
16cc67d8), **G** = ggml-fork tq8.cu.

| # | Kernel | Tier | Types | Fusion (inside / boundary) | Start from | Basalt does differently (in my words) | Reused by |
|---|---|---|---|---|---|---|---|
| K1 | **Step inputs**: token embedding row(s) to F32, X = 4 copies; n-gram rows gathered from a pinned staging buffer | P | all dense + F8_E4M3 (NVIDIA's n-gram table) + IQ4_NL (Unsloth's table) | one launch with K2's input; host only hashes and copies 16 rows | F (k_embed), E (quant.h deq for the host side) | stages the token's n-gram rows before the graph on the host (the hash is 64-bit host work) and keeps only the device half in the captured graph | all families (embedding); PLE: qwen4exp only |
| K2 | **PLE block** (layer 1): key/value products, norms, sign-sqrt gate, dilated conv, X += | P | all dense | products + epilogue in one launch, gate/conv in a second | F (k_ple; its state now read into registers) | same structure; runs only on layer 1 by metadata | qwen4exp (and Flash-Next) |
| K3 | **HC read** (stream mixer): apply previous block's output to X with 2 sigmoid(inject), per-copy RMS norm, down+inject 8,192 -> 260 (split-K, fixed-order sums), silu, up 256 -> 8,192 with sigmoid, mean over copies -> h as F32 + q8 (+ f16 for T experts). Optional tail: router 2,048 -> 256, softmax, top-8, renorm, shared gate | P, T (window: weights read once for k tokens), B (PDL; TMA for the up slice) | Q8_0 (from bf16_q8), BF16/F16 fallback, FP8 E4M3 if a file has it | **one launch per mixer**, with the previous output folded in (no separate inject kernel). Router tail in the same launch before experts | F (k_hcnorm + split-K products + k_hcmix2: three launches today) | one persistent kernel per read: a queue of dependent work items (down items, then up slices, then router items, then top-k) handed on through counters in global memory, one CTA per SM; prefetches the next read's weights into L2 when done; weights as int8/FP8 rows with one scale a row | qwen4exp only as written; the fold-previous-output idea applies to deepseek4 (mhc) and nemochonk's streams |
| K4 | **Dense products** (1-16 columns): up to 4 matrices sharing one input; epilogues store / silu / 2sigmoid / split-K part / GDN conv / keep-for-next-read | P (dp4a, k <= 4), T (int8 MMA, k >= 4), B (cp.async.bulk/TMA ring + PDL) | all dense | the workhorse: GDN in (with conv epilogue), GDN out, attention in/out, PLE, shared expert | E (wdot half-unit dots: P only), F (k_qgemv segments + epilogues), G (16-byte async row copies) | int8-row weights (one FP32 scale a row) or GGUF blocks; a persistent ring of cp.async stages, issued before the dependency wait because weights are constant; a fixed summation order so a token's result is identical in any window width | every family |
| K5 | **GDN step**: conv + silu, L2 norms, beta/decay, delta-rule recurrence over the window's tokens in order, gated RMS norm, q8 out; leaves the state at window start untouched until commit | P (FP32, warp shuffles), B (clusters: a value head over 4 CTAs) | state F32 | one launch: conv may stay in K4's epilogue; recurrence + gated norm together | F (k_dnrec fused variant) | the whole GDN middle (in-products -> recurrence -> out product) is one persistent kernel at one token; a window version keeps state in registers across the window's tokens; a separate commit replays the accepted prefix | qwen35, qwen35moe, qwen3next, sensenova_loop, qwen4exp; nemochonk's GDP (3 updates a token) is a variant |
| K6 | **GDN commit** after a check: state and conv history advanced to the accepted token | P | F32 | one launch for all 30 layers | none (tierlm keeps undo points in ggml) | recomputes from the kept q/k/v/gates rather than storing a state per token | the same GDN families |
| K7 | **Attention prep**: q/k RMS norm, NeoX rotation of 64 dims, K/V into the cache (f16; q8 / q5 / q4 for 8-, 5-, 4-bit context memory), indexer key appended, block key pooled at each 4th cell | P | KV f16, q8, q5, q4 | one launch | F (k_attprep) | INT8/NVFP4 KV appends in the same launch, with rotation for NVFP4 | every attention family (rotation variants: YaRN, partial, sliding) |
| K8 | **QSA select**: score finished blocks, radix top-512 | P | f16 block keys | two launches (score spread over the card, select in one block) or one with a cluster | F (k_qsa_score, k_qsa_select) | two-pass and cluster variants; a window's queries share the selection work | qwen4exp; the top-k selector generalises to nemochonk's and deepseek4's indexers |
| K9 | **Attention decode**: span = all cells (<= 2,052) or the selected blocks + own block; 8 query heads per KV head, hd 256; 32 parts; combine + sigmoid(gate) + q8 in the out product's prologue | P (FP32), T (MMA once window x 8 heads >= 32 rows) | KV f16, q8, q5, q4 | parts in one launch; combine folded into K4 (attention out) | F (k_attn, k_attcomb) | separate decode, verify and draft bodies; tensor-core attention for windows and NVFP4 KV | every attention family (gpt-oss sinks + sliding window, gemma4 sliding/global + softcap as options) |
| K10 | **Router + top-k** (standalone when not in K3) | P | F32/BF16/F16 router | in K3's tail for qwen4exp | F (k_topk) | top-k by rank (each expert counts how many beat it) in one parallel pass; tierlm's fused pick measured slower in the gate/up kernel (see WHY_IT_CIRCLED) | all MoE: softmax-then-top-k (qwen), top-k-then-softmax (gpt-oss), sigmoid + bias groups (deepseek, nemotron) as variants |
| K11 | **Experts gate+up + SwiGLU**, grouped: the window's (token, expert) pairs sorted by expert so each expert's rows are read once for all its tokens; the shared expert as a 9th pick; each expert's NVFP4 FP32 scale | P (warp a row, dp4a), T (int8 MMA with per-group scales, or f16 MMA from exact E2M1 x UE4M3 decode), B (sm_120a E2M1 convert, TMA stages) | NVFP4, MXFP4, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, Q8_0, Q2_K, Q3_K, IQ2/IQ3, Q2_0 | one launch, plan (grouping) built inside it from the router's ids | F (k_expgu: one token only) | weights as the MMA's M side, few tokens per expert as the N side; K streamed through shared-memory stages; the activation (SwiGLU) and quantize in the epilogue; all experts of a layer in one persistent launch with the combine | all MoE families (activation variants: gpt-oss clamped SwiGLU with biases, nemotron relu^2, gemma4 GeGLU) |
| K12 | **Experts down + combine**: grouped down products, weighted sum in pick order, + shared expert x its gate; result kept for the next K3 (qwen4exp) or added to the residual (others) | as K11 | as K11 | one launch (or merged with K11 as a persistent kernel, stage 2) | F (k_expdown) | the last block to finish a span of columns does that span's combine, so no separate combine launch | all MoE |
| K13 | **Head + pick partials**: 248,320 rows, per-block max, top-k candidates and sum of exp; draft-vocabulary mode reads only listed rows (+ context rows) | P, T (k columns), B | Q8_0, Q6_K, Q5_K, BF16 (and the rest of dense) | one launch; K14 finishes | F (plain products) | an exact two-stage head: a coarse pass over the top 6 bits of each int8 code gives an exact interval per logit, then only rows that can reach the top K are scored exactly; tierlm could do the same as a load-time repack of a Q8_0 head (allowed: the file doesn't change) | every family (gemma softcap as an epilogue) |
| K14 | **Sampler / acceptance**: penalties on seen tokens, temperature, top-k/top-p/min-p, draw; for checks, greedy compare or speculative rejection per position; writes tokens + count (16 bytes) | P | F32 logits | one launch after K13 | tierlm's CPU sampler (to port); MTP's GPU pick (0.9.8.2) | all on the device; the host learns only the kept tokens through mapped memory (a "doorbell") | every family |
| K15 | **DFlash 2 drafter**: fc over the 5 tapped layers' hidden states into its context ring; 5 layers over an 8-token block (dense products are K4 with 8 columns; per-token convolutions; attention over ring + block); top-16 candidates per slot through the head (K13, draft vocabulary); candidate selector walk | P, T | its weights BF16 at load -> Q8_0 (or as stored) | ~45 launches a pass; selector walk on the GPU (today the CPU walks it, R: dflash.h) | tierlm dflash.cpp (ggml graph) | keeps the listed tokens' selector rows on the card and the rest in pinned RAM; drafts a 7-token block in one pass | qwen4exp now; other block drafters later |
| K16 | **MTP step**: K3/K4/K7/K9/K10-K12 at one token + draft-vocabulary head | P, T | as the model | the same kernels; its own small graph | tierlm MTP path | MTP experts at 2 bits in its pack; draft vocabulary with an added tier | qwen35/3next/qwen4exp/nemochonk MTP |
| K17 | **Window prefill of the drafter context / KV** for accepted tokens | P, T | | part of K15 | | | |

Not kernels but required for the same yardsticks: the RAM-expert CPU worker's dot products (AVX2/AVX-512, Arm NEON) for
Y4-Y8, now done with ggml-cpu's functions through a proc address (R: ggml fork b1a0efb8). Rule 3 removes ggml, so the
CPU side needs its own expert kernels too. The PLAN's tiers cover only the GPU.

## Fusion boundaries a layer (stage 1, ~316 launches a token)

GDN layer (7): K3 (fold previous output; mixer) -> K4 GDN in (+conv epilogue) -> K5 recurrence + gated norm -> K4 GDN out
(kept) -> K3 (fold; mixer; router; top-8; shared gate) -> K11 (8 + shared) -> K12 (kept).

Attention layer (10): K3 -> K4 attention in (5 matrices) -> K7 -> K8 score -> K8 select -> K9 parts -> K4 out (combine in
prologue) -> K3 + router -> K11 -> K12.

Per token also: K1, K2 x2, last mixer, K13, K14.

Stage 2 (~200): K4 GDN in + K5 + K4 GDN out as one persistent kernel; K11 + K12 as one persistent kernel. Persistent
kernels need every CTA resident and must not wait on work queued after them; on AMD (no PDL) they are the main way to cut
launch cost.

## Order to build (by time saved on Y1)

1. Window versions of K4, K5/K6, K9, K11/K12, K13, K14 with one captured graph per width: removes the ggml checks.
2. K11/K12 grouped by expert with int8 MMA (T): the extra experts are 1.7 ms of a 6 ms check.
3. K3 as one launch with the previous output folded in and the router tail.
4. K15 on the GPU with the draft-vocabulary head and the selector walk on the device.
5. Stage-2 persistent GDN middle and MoE.
