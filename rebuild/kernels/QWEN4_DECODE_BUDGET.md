# Qwen4-35B-A3B decode budget (compartments 3 and 4)

Agent C, 2026-12-19. Analysis only; nothing here ran on a GPU. Every number is marked **R** (read from a file, commit or
Basalt doc), **D** (derived here; `budget.py` in this folder does the arithmetic) or **A** (assumed; to be measured).

## Answer first

- **>500 tok/s on Y1 is reachable with the GGUF files as they are** (no converted files). The NVFP4 GGUF as tierlm loads
  it reads 3.27 GB a token, about 6% more than Basalt's converted pack (D); that costs about 0.1 ms a token, not the
  gap.
- **Plain decode is not where Y1 is lost.** The ggml-fork token engine already profiles at 3.06-3.19 ms a word on Q4 (R:
  commit 3b90cbb8 in EHTi-Chad/ggml), close to Basalt's plain 3.19 ms (313 tok/s, R). The PLAN's "176 tok/s, 5.45 ms"
  is from before that engine existed (R: ENGINE_PLAN, commit e3914d9). Re-measure Y2 before using it as a gate.
- **Y1 is lost in the checks.** Today every check of guesses runs ggml's graph (the engine takes only one-token steps,
  R: model_engine.cpp), with about 1 ms to build and place the graph and 2-3 ms to read logits back (R: ENGINE_PLAN).
  With those costs the model gives 350-460 tok/s even at Basalt's plain speed; without them, 565 (D).
- **500+ needs all three of: multi-token checks inside the engine, DFlash 2, and a plain step of about 3.4-3.6 ms**
  (280-295 tok/s plain). A draft vocabulary is worth about 5% (20-30 tok/s) and is the margin, not the cause. MTP
  alone tops out around 420-470 tok/s on code even at Basalt's plain speed (D), so DFlash 2 is required.
- **The PLAN's plain-decode floor of 235 tok/s (75% of Basalt) is too low for Y1**: at 4.26 ms a plain step, DFlash 2 at
  Basalt's code acceptance gives 470-490 tok/s (D). Set the qwen4exp plain target at about 290 tok/s (3.4 ms).

## 1. The model (geometry)

Qwen4-35B-A3B, `qwen4exp` (R: Basalt `include/basalt/models/qwen4exp/shape.hpp` kA3b shape; tierlm GETTING_STARTED; the
same shapes as tools/kbench.cpp's Q8_0 list):

| Part | Size |
|---|---|
| Hidden width E | 2,048 |
| Layers | 40: 30 Gated DeltaNet (GDN), 10 gated attention with QSA (every 4th layer) |
| Hyper-connections | 4 copies of the residual (X is 4 x 2,048 floats), mixer rank 256; a mixer before every block (2 a layer) and one before the head: 81 |
| GDN | 16 key heads, 32 value heads, head width 128, conv 4 taps over 8,192 channels; output gate sigmoid |
| Attention | 16 query heads x 256 (query and its gate: 8,192 rows), 2 KV heads x 256, 64 rotated dims |
| QSA indexer | 4 query heads x 128, 1 key x 128, blocks of 4 cells, budget 2,048 cells (512 blocks) |
| Experts | 256 routed, top 8, width 512; 1 shared expert of width 512 with a sigmoid gate |
| Vocabulary | 248,320 |
| n-gram embedding (PLE) | layer 1 only: 16 rows of 128 from a table of ~20 billion weights (10.7 GiB as IQ4_NL), key [2,048 -> 8,192], value [2,048 -> 2,048] |

Check (D): the BF16 parts of the NVFP4 file add up to 4.55 GB and the experts' reads to 0.57 GB a token: ENGINE_PLAN's
"about 5 GB read per word" (R).

## 2. Every operation in one decode step, with bytes read a token

Files:
- **(a) NVIDIA's NVFP4 GGUF as tierlm loads it**: experts NVFP4 (0.5625 B a weight, with each expert's FP32 scale); all
  BF16 products read as Q8_0 through `bf16_q8` (1.0625 B a weight) (R: model.cpp, ENGINE_PLAN); router F32 (A: llama.cpp's
  converter keeps `ffn_gate_inp` in F32).
- **(b) Unsloth UD-Q4_K_XL**: experts about 5.3 bits a weight, Q4_K to Q6_K by layer (R: Basalt
  docs/precision/calibrated-nvfp4.md). Dense, shared-expert and head types are **A** (Q8_0 dense, Q6_K head); the lower
  case (dense Q6_K) is given too. Run `tierlm-inspect` on the file to replace this guess.

Context 4,096 cells unless stated. Bytes are a token's total over all layers.

| # | Operation | Per | What it does | Weights a token | (a) NVFP4 MB | (b) UD MB | Notes |
|---|---|---|---|---|---:|---:|---|
| 1 | Token embedding | token | one row of `token_embd` to F32, copied 4 times into X | 1 row | 0.002 | 0.002 | today read on the CPU and uploaded (R) |
| 2 | n-gram rows | token | hash of the last tokens -> 16 table rows (host table) | 16 rows | 0.002 | 0.002 | table stays in RAM; host-side hash (R: model_engine.cpp) |
| 3 | PLE block | layer 1 | key and value products from the 16 rows, key/query norms and gate, dilated conv, added to X | 21.0 M | 22.3 | 22.3 (Q8_0 A) | before layer 1's first mixer |
| 4 | HC mixer, before attention/GDN | 40 | apply the previous block's output to X (x 2 sigmoid(inject)), RMS norm of each copy, down+inject [8,192 -> 260], silu, up [256 -> 8,192] with sigmoids, mean over copies -> h | 4.23 M each | 181.9 | 181.9 | 260 rows of 8,192: needs split-K to fill the card |
| 5 | GDN in | 30 | qkv+z [2,048 -> 12,288], beta/alpha [2,048 -> 64] | 25.3 M each | 806.4 | 806.4 / 622.5 | the largest dense item: 25% of the token |
| 6 | GDN conv + norms | 30 | 4-tap causal conv + silu over 8,192 channels, L2 norm of q and k per head, beta = sigmoid, decay = softplus(a+dt) x A | small | 5.9 (conv state r+w) | same | fusable into #5's epilogue (done today) |
| 7 | GDN recurrence | 30 | per value head: state 128 x 128 F32 decayed, delta rule update, read out | 2.1 MB state r + w each | 125.8 | 125.8 | state traffic is 4% of the token |
| 8 | GDN gated norm | 30 | RMS norm x weight x sigmoid(z), to 8-bit | small | - | - | fused into #7 today |
| 9 | GDN out | 30 | [4,096 -> 2,048] | 8.39 M each | 267.4 | 267.4 / 206.4 | result folded into the next mixer (#4/#14) |
| 10 | Attention in | 10 | q+gate [2,048 -> 8,192], k, v [2,048 -> 512 each], indexer q [2,048 -> 512], indexer k [2,048 -> 128] | 21.4 M each | 214.5 | 214.5 / 165.6 | one launch for all five |
| 11 | Attention prep | 10 | q/k RMS norm per head, NeoX rotation of 64 dims, K/V into the f16 cache, indexer key appended; at each 4th cell the block key (mean, norm, rotate) | small | 0.1 | 0.1 | |
| 12 | QSA select | 10 | past 2,048 cells: score every finished block (sum over 4 heads of relu(q.k)/sqrt(128)), keep the top 512 blocks | ctx/4 keys x 256 B | 0 at <= 2K; 10.5 at 16K; 168 at 256K | same | dense attention below 2,048 cells |
| 13 | Attention | 10 | over min(ctx, 2,052) cells: 8 query heads per KV head, hd 256, split into 32 parts, combined, x sigmoid(gate) | 2 KB a cell | 42.0 | 42.0 | the span stops growing at 2,052 cells: context length barely matters |
| 14 | Attention out | 10 | [4,096 -> 2,048] | 8.39 M each | 89.1 | 89.1 / 68.8 | folded into the next mixer |
| 15 | HC mixer, before the experts | 40 | as #4 | 4.23 M each | 181.9 | 181.9 | |
| 16 | Router + top-k | 40 | [2,048 -> 256], softmax over 256, top 8, renormalised; shared-expert gate [2,048 -> 1] | 0.52 M each | 83.9 (F32) | 83.9 | BF16 copy would halve it (accuracy check first) |
| 17 | Shared expert | 40 | gate+up [2,048 -> 1,024], SwiGLU, down [512 -> 2,048], x sigmoid gate | 3.15 M each | 133.7 | 133.7 / 103.2 | can ride in the routed experts' launches as a 9th expert |
| 18 | Routed experts gate+up | 40 | 8 picks x [2,048 -> 1,024], SwiGLU, to 8-bit | 16.8 M each | 377.5 | 444.6 | |
| 19 | Routed experts down | 40 | 8 picks x [512 -> 2,048], weighted sum, + shared expert | 8.39 M each | 188.7 | 222.3 | result folded into the next mixer |
| 20 | Last mixer | 1 | down [8,192 -> 256] and up, no inject -> h | 4.2 M | 4.5 | 4.5 | |
| 21 | Output head | 1 | [2,048 -> 248,320] | 508.6 M | 540.3 | 417.2 (Q6_K A) | 17% of the token |
| 22 | Token pick | 1 | greedy or the full sampler over 248,320 logits | 1 MB logits | 1.0 | 1.0 | today 1 MB copied to the CPU every word (R: tlm-engine.cu) |
| - | Activations, partial sums | - | | | 8.0 (A) | 8.0 | |
| | **Total** | | | | **3,272** | **3,249 / 2,900** | |

Shares of (a) (D): GDN projections 33%, experts 17%, output head 17%, mixers 11%, attention projections 9%, states 5%,
shared expert 4%, router 3%.

## 3. Memory-bound floors

Floor = total bytes / bandwidth. Peak from the vendors' specs (R); practical is A: 1.5 TB/s on the 5090 is the top of
what ggml's Q8_0 product reaches on large matrices there (1.3-1.5 TB/s, R: ENGINE_PLAN kbench), 80-84% of peak
elsewhere. RX 9070 XT's 64 MB Infinity Cache would hold the GDN states and small weights between tokens only if the
weights' stream doesn't evict them (it will), so it is not counted.

| Card | Peak GB/s | Practical GB/s (A) | (a) NVFP4: floor at peak / practical | (b) UD (dense Q8_0 / Q6_K) at practical |
|---|---:|---:|---|---|
| RTX 5090 32 GB | 1,792 | 1,500 | 1.83 ms (548 tok/s) / 2.18 ms (458) | 2.17 ms (462) / 1.93 ms (517) |
| RTX 5080 16 GB | 960 | 800 | 3.41 ms (293) / 4.09 ms (245) | 4.06 ms (246) / 3.62 ms (276) |
| RTX 3070 Laptop 8 GB | 448 | 370 | 7.30 ms (137) / 8.84 ms (113) | 8.78 ms (114) / 7.84 ms (128) |
| RTX 2070 Super 8 GB | 448 | 370 | 7.30 ms (137) / 8.84 ms (113) | 8.78 ms (114) / 7.84 ms (128) |
| RX 9070 XT 16 GB | 645 | 520 | 5.07 ms (197) / 6.29 ms (159) | 6.25 ms (160) / 5.58 ms (179) |

Only the 5090 holds the whole model. On the others these are the floors **if** it fitted. With experts in RAM the floor
is the larger of the card's part and the RAM part (D, A for the RAM speeds and the share of expert reads that hit VRAM):

- RTX 5080, Y5 (UD-Q4_K_XL, 128K): about 11 GB of experts fit (half of them); if 80% of the expert reads hit the VRAM
  copies, the CPU reads ~0.13 GB a token from DDR5 at ~65 GB/s: ~2 ms, under the card's ~3.8 ms. Ceiling ~250 tok/s
  plain; today 124 tok/s with MTP (R: README).
- RTX 3070 Laptop / 2070 Super, Y6/Y7 (Q4_K_M, 32K): ~0.6 GB of expert reads a token, about half from DDR4 at ~38 GB/s:
  ~8-9 ms from RAM alone, ~110 tok/s ceiling before the CPU's arithmetic. Today 31.9 tok/s on UD-IQ3_XXS (R: README).
  These yardsticks are bound by the CPU worker and PCIe, not by the GPU kernels this document budgets.
- RX 9070 XT, Y8 (Q4, 128K, 8-bit KV, goal 60): card floor ~160-180 tok/s if all fitted; with half the experts in RAM
  the RAM part dominates (~4-5 ms), so 60 tok/s is a kernel-overhead and CPU-worker target, not a bandwidth one.

## 4. Launch counts

| Path | Kernels a token | Source |
|---|---:|---|
| ggml graph (0.9.12, UD-Q4_K_XL) | ~1,400 | R: GGML_CHANGES change 14 (1,637 -> 1,402) |
| ggml graph, NVFP4 before fusions | ~2,500 | R: ENGINE_PLAN (370 products + 360 quantizes + ~1,800 small) |
| ggml-fork token engine (tlm-engine.cu) | ~660 | D: counted from `record()`: ~15 a GDN layer, ~20 an attention layer |
| Target, stage 1 (separate fused kernels, below) | ~316 | D |
| Target, stage 2 (persistent GDN middle and MoE, as Basalt) | ~200 | D |
| Basalt | ~180-220 | D from its kernel descriptions (one HC read, one GDN middle, one MoE launch a layer, attention a few more) |

Cost of a launch boundary: the ggml-fork engine spends 3.06-3.19 ms a word for ~2.9-3.2 GB, i.e. ~1.0-1.2 ms that is not
bandwidth, ~1.6-1.9 us per launch (D). `budget.py` uses 1.8 us with graphs and PDL; 3.5 us is assumed without PDL
(RTX 20-40, AMD), so launch count weighs twice as much on those cards.

## 5. Budget 1: plain decode (Y2), RTX 5090, NVFP4 file

Target 3.40 ms (294 tok/s), stretch 3.18 ms (314 tok/s, Basalt's level). The PLAN's 235 tok/s (4.26 ms) is met with a
large margin by this plan and is not enough for Y1 (section 6). Each line is one kernel (or one fused group) and its
budget includes its launch boundary and ramp.

| Kernel (stage 1) | Launches | MB (a) | Floor at 1.5 TB/s, us | Budget, us | Each, us |
|---|---:|---:|---:|---:|---:|
| Step inputs (embedding row, n-gram rows from pinned memory, X) | 1 | 0 | 0 | 30 | 30 |
| PLE block (layer 1): key/value product + gate/conv | 2 | 22 | 15 | 30 | 15 |
| HC read before the block (folds the previous output in) | 40 | 182 | 121 | 240 | 6.0 |
| HC read before the experts, with router, top-8 and shared gate | 40 | 266 | 177 | 300 | 7.5 |
| GDN in (qkv+z, beta/alpha) with conv epilogue | 30 | 806 | 538 | 640 | 21.3 |
| GDN recurrence + gated norm, 8-bit out | 30 | 132 | 88 | 150 | 5.0 |
| GDN out (result kept for the next HC read) | 30 | 267 | 178 | 225 | 7.5 |
| Attention in (q+gate, k, v, indexer q, k) | 10 | 215 | 143 | 175 | 17.5 |
| Attention prep (norms, rotation, cache appends, block key) | 10 | 0 | 0 | 30 | 3.0 |
| QSA score + top-512 select (work only past 2,048 cells) | 20 | 3 | 2 | 40 | 2.0 |
| Attention, 32 parts (combine and gate in the out product's prologue) | 10 | 42 | 28 | 90 | 9.0 |
| Attention out | 10 | 89 | 59 | 75 | 7.5 |
| Shared expert (inside the experts' two launches) | 0 | 134 | 89 | 110 | - |
| Routed experts gate+up, SwiGLU | 40 | 378 | 252 | 330 | 8.3 |
| Routed experts down, weighted sum, + shared | 40 | 189 | 126 | 180 | 4.5 |
| Last mixer | 1 | 5 | 3 | 8 | 8 |
| Output head with per-block max/top-k partials | 1 | 540 | 360 | 390 | 390 |
| Token pick / sampler on the GPU (8-16 bytes back) | 1 | 1 | 1 | 15 | 15 |
| Host work a word (graph launch, readback, streaming) | - | - | - | 120 | - |
| **Sum** | **316** | **3,270** | **2,180** | **3,178** | |
| Slack to the 3.40 ms target | | | | 222 | |

Where today's engine is against this (R: ggml fork 00aaedc8, its first profile at 5.7 ms a word): mixer reads 1.35 ms
(budget 0.54 ms), experts gate/up 1.2 ms (0.33), norms 0.37 ms (0 here: inside the reads), router 0.16 ms (inside the
read). Later commits brought the word to ~3.1 ms; no newer split was recorded.

Stage 2 (persistent kernels for the GDN middle and the MoE, ~200 launches) takes ~0.2 ms more out; it is what would carry
the stretch figure on cards without PDL.

## 6. Budget 2: Y1 with drafting (target > 500 tok/s)

### Model (D, `budget.py`)

A check of k tokens (the chosen token and k-1 guesses) costs one plain step plus delta(k), plus the drafter:

- delta(k): the extra experts (tokens pick different experts; expected distinct experts a layer for k tokens of random
  top-8 picks of 256: 16 at k=2, 31 at k=4, 44 at k=6, 57 at k=8), the per-token attention, GDN steps, head columns and
  acceptance (0.081 ms a token). The dense weights and the head are read once.
- **Calibration on Basalt**: structured output 1,080 tok/s at "over 7 tokens a window" (R) gives ~6.76 ms a window; minus
  Basalt's plain 3.19 ms and a DFlash 2 pass (~0.42 ms) leaves delta(8) = 3.15 ms. The bandwidth model alone gives 3.0
  ms: it agrees within 5%, so the model is pinned to Basalt's measured behaviour.
- Acceptance solved from Basalt's own numbers with this model (D): DFlash 2 per-guess chance alpha 0.77 on code (580
  tok/s, Chad's Y1 run), 0.97 structured, 0.62 conversation, 0.47 prose; MTP 0.73 structured, 0.49 conversation, 0.31
  prose. MTP keeps 0.13-0.25 less per guess than DFlash 2, so on code MTP is ~0.55-0.63 (A).
- Drafter costs (D): DFlash 2 pass 0.74 ms scoring the whole head for 7 slots, 0.42 ms with a 24,000-token draft
  vocabulary (+1,024 context rows); MTP guess 0.45 ms whole head (tierlm measured 0.58, R: README 0.9.8.2), 0.12 ms with
  the draft vocabulary.
- Expert overlap between neighbouring tokens is unknown (A): random picks (no overlap) are the conservative case; 30%
  extra overlap makes delta(8) 2.45 ms instead of 3.14. Measuring it on Y1's reply is cheap (tierlm already records each
  word's experts) and should be done first.

### What Y1 gives (tok/s, best window, no extra overlap)

| Plain step | DFlash 2, whole head | DFlash 2, draft vocabulary | MTP, draft vocabulary |
|---|---:|---:|---:|
| 4.26 ms (235 tok/s, PLAN floor) | 471 (k=7) | 492 (k=6) | ~390 |
| 3.70 ms (270) | 509 (k=6) | 535 (k=6) | ~420 |
| 3.40 ms (294, this budget) | 530 | 560 (k=6) | ~440 |
| 3.19 ms (313, Basalt) | 551 (k=6) | 581 (k=6) | 422-472 |
| 3.19 ms with 30% expert overlap | 590 | 637 | - |

(DFlash 2 at alpha 0.769; MTP at alpha 0.55-0.65.)

### What 500 tok/s needs

Tokens a check >= 0.5 x (check + draft in ms). For DFlash 2 (D):

| Plain step | Whole head: alpha, window, tokens a check, ms a check | Draft vocabulary |
|---|---|---|
| 4.26 ms | >= 0.79, 7, 3.9, 7.7 ms | >= 0.78, 7, 3.7, 7.4 ms |
| 3.70 ms | >= 0.76, 6, 3.4, 6.7 ms | >= 0.74, 6, 3.2, 6.4 ms |
| 3.40 ms | >= 0.74, 6, 3.2, 6.4 ms | >= 0.71, 5, 2.8, 5.7 ms |
| 3.19 ms | >= 0.72, 5, 2.9, 5.8 ms | >= 0.69, 5, 2.7, 5.5 ms |

MTP with the draft vocabulary needs alpha >= 0.69 at a 3.19 ms plain step (>= 0.64 at 2.9 ms): above what MTP shows on
code. **DFlash 2 is required.**

### The check budget (window of 6, plain step 3.40 ms, draft vocabulary)

| Part | ms |
|---|---:|
| One pass of every weight and the head for 6 columns, launches (= the plain step) | 3.40 |
| Extra routed experts (44 distinct a layer instead of 8: +36 x 40 x 1.77 MB = 2.55 GB) | 1.70 |
| Per-token work for 5 more tokens (attention, GDN steps, head columns, acceptance, GDN commit) | 0.40 |
| DFlash 2 pass (5 target layers' taps into its context, 7-token block, draft-vocabulary head, selector) | 0.42 |
| Acceptance on the GPU, 16 bytes back, next check's inputs | 0.10 |
| **Check** | **6.02** |
| Tokens a check at alpha 0.769, window 6 | 3.43 |
| **Y1** | **570 tok/s** |

### Which of the three it needs

1. **Multi-token checks inside the engine** (captured per window width, logits never leave the card, acceptance on the
   GPU): without it the ggml checks' +1.5 to +4 ms each drop Y1 to 350-460 tok/s at any plain speed (D). Necessary.
2. **DFlash 2**: necessary (MTP's ceiling on code is below 500 by the model).
3. **Draft vocabulary**: +20-30 tok/s. Needed only if the plain step ends above ~3.6 ms; otherwise margin. It can be built
   without a converted file (a token-id list measured by tierlm on its own outputs, or from the tokenizer, plus the
   conversation's own tokens as Basalt does), but it changes no output only if the target still scores the whole head
   when checking (it does).

Also needed: the window size chosen per check from measured check costs and the drafter's confidence (tierlm already
adapts for MTP; Basalt prices each window size from measured rounds). Sampling (temperature > 0) lowers acceptance;
Y1's 580 was with Basalt's defaults, so tierlm's Y1 runs should use the same temperature to compare.

## 7. Uncertainties, and what to measure first

1. Y2 end to end with the ggml-fork engine on the NVFP4 file at 256K (the 3.1 ms figure is Q4, from the engine's own
   profile, not a tok/s run).
2. Expert overlap between neighbouring tokens on Y1's reply (decides delta(k) by up to 25%).
3. UD-Q4_K_XL's dense and head types (`tierlm-inspect`).
4. tierlm's DFlash 2 acceptance on Y1 against Basalt's (the same drafter weights; tierlm walks the selector on the CPU).
5. Practical bandwidth of a well-written product on each card (kbench on every card, not only the 5090).
6. Launch-boundary cost without PDL on RTX 20-40 and with HIP graphs on RDNA3/4 (assumed 3.5 us; ROCm graph launches
   have been slower than CUDA's).
