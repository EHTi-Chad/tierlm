# Basalt's hot path for Qwen4-35B-A3B on the RTX 5090, and what tierlm should build

Written 2026-12-20 from Basalt's source (read-only, /home/claude/ref/basalt/basalt-main) and tierlm's
engine (engine/families/qwen4exp, engine/kernels). Basalt's methods are described here in my own words. No code is
copied. File:line references point into Basalt's tree unless marked "tierlm". There is no GPU here, so every "ms saved"
figure is an estimate from byte counts and launch counts, not a measurement. Each one has to be checked on Chad's 5090.

## 0. Scale of the problem (the numbers everything else is measured against)

- Weights read per token (A3B shape: width 2048, 4 hyper-connection streams with rank 256, 30 GDN + 10 QSA layers, 256
  experts top-8 with ff 512, one shared expert, vocab 248,320), at 8 bits for dense and 4.5 bits for experts:
  hyper-connections ~0.50 GB, GDN projections ~1.0 GB, QSA projections ~0.28 GB, shared experts ~0.13 GB, routers
  0.04 GB, routed experts ~0.57 GB, head ~0.51 GB. Total **~2.9-3.0 GB per token, ~1.65 ms at ~1.8 TB/s**.
- Basalt plain decode: 313 tok/s (docs table, 400 W) to 382 tok/s (our Dec 19 run). That is **2.6-3.2 ms a token, about
  55-65% of bandwidth**.
- tierlm new engine: step ~6-8 ms (~25% of bandwidth), 5-token check ~15 ms, DFlash drafter ~6 ms a check.
- Basalt with DFlash: 1,080 tok/s on structured output at more than 7 tokens kept a window. That works out to about
  6.5 ms per round (an 8-wide window plus the draft). Y1 gives 580 tok/s.

Basalt's pack is not the GGUF tierlm reads, and three differences matter:
- Dense projections are int8 rows with an FP32 scale per row (`dense_i8`, docs/model-file/qwen4-35b-a3b.md:96).
- The hyper-connection matrices are FP8 E4M3 rows with a BF16 scale per row (`hc_fp8`).
- The head is int8 rows (`head_i8`), held on the card as bit planes.

tierlm turns NVIDIA's BF16 tensors into Q8_0 at load (`bf16_q8`), so the bytes per weight are about the same: 8.5 bits
against 8. **The byte budget is not the gap. How the bytes are read is.**

One useful finding: NVIDIA's NVFP4 GGUF expert blocks (tierlm engine/quant.h:220) are byte for byte the layout
Basalt's expert tensor-core tiles decode (src/kernels/cuda/expert_tile.cuh:115-133). Each 64-value block is 36 bytes:
4 UE4M3 scale bytes, then four 8-byte sub-blocks, with the low nibble holding value j and the high nibble value j+8. A
separate FP32 scale applies to each expert. **tierlm needs no repack to run Basalt-style FP4 tiles.** It only needs
pointer arithmetic across its separate gate/up/down tensors and its per-expert scale tensors.

---

## 1. The decode step / window, kernel by kernel

**What Basalt does** (decode/verify/record*.cpp, Verifier::WindowRecorder):

- **One CUDA graph per window width T** (`exec_[T]`, capture.cpp:45; T = 1..16, `kVerifyMaxT`). A plain token is the
  T = 1 graph. The graph holds all 40 layers, the head and the greedy pick. It is captured the first time each width
  is used, then replayed with one `cudaGraphLaunch` per window (execution.cpp:197). The window's inputs (tokens,
  positions, step words) are staged into fixed device buffers before the launch, so the graph never changes.
- **Stream order inside the graph** (record.cpp:30-40): pre(0) | post(0) pre(1) | post(1) pre(2) ... Here "pre" is a
  layer's mixer and router, and "post" is its experts and combine, so the next layer's mixer is queued right behind
  the experts.
- **Main-stream launches per GDN layer, small T** (record_layer.cpp:41-506, record_moe.cpp:31-250), all-resident
  NVFP4 case:
  1. `hc_fused_read`, attention half. This is one persistent kernel with one CTA per SM. Its work is a queue of items
     (88 "down" items, then "up" slices, plus router items when present), handed on through counters in global memory
     instead of kernel boundaries (include/basalt/models/qwen4exp/kernels/hc_fused.hpp:1-20). It does all of these:
     - the previous layer's FFN add (R' = R + bo * 2 sigmoid(inj));
     - the per-stream RMS norm;
     - the down/inject products on the 8-bit copies;
     - silu, then the up product and the gated mean;
     - writing `mixed` and its q8_1 rows, so no separate quantize launch is needed.

     When T is small it also forms the previous layer's routed-expert **combine** itself (`comb_def`,
     record_moe.cpp:225). At its end it prefetches the next read's weights into L2 (`pf[]`, record_layer.cpp:224-226).
  2. `mid_chain`: the rest of the GDN layer as **one persistent kernel** (kernels/mid_chain.hpp:1-13):
     - qkv+z projections on int8 tensor cores;
     - conv1d + SiLU + q/k L2 norm, the alpha/beta gates, the delta-rule recurrence over the window, and the gated RMS
       norm;
     - the q8_1 of the output;
     - the output projection.

     Phases hand over through global counters. It is a PDL dependent of the first read, so its first projection tiles
     are already issued when the read ends (record_layer.cpp:258-264). Without the mid chain (wider T, or other
     types), the same work is `dense_tc_pair` (qkv+z in one launch), then `dec_gdn_rec`, then `dense_tc` (out).
  3. `hc_fused_read`, FFN half (same kernel).
  4. Router: `bf16_gemv_fp32_mmvf_pair`, one launch reading the BF16 router once for all T rows, with the shared
     expert's gate row as one more row (record_layer.cpp:408-411).
  5. `native_router_plan`: softmax top-8 plus the **expert plan** (groups of entries per expert, slot pointers), with
     no host involvement (record_layer.cpp:418-425).
  6. `moe::gate_up_tile`: grouped gate+up+SwiGLU on tensor cores, reading the FP32 `mixed` rows directly (no
     activation-conversion launch for small windows; moe_tile.cu:219-221).
  7. `moe::down_tile`, writing per-entry rows (`parts`).
  8. The combine is usually folded into the next layer's step 1. Otherwise it is one `native_moe_combine_multi`
     launch.

  Alongside this, on a side stream at the highest stream priority (record_layer.cpp:480-505): the shared expert
  (`shared_expert_multi`: gate/up, then down, 2-3 launches), forked after step 3 and joined before the combine.

  **Count: about 7 launches per GDN layer on the main stream plus ~3 on the side stream. About 280 main-stream launches
  per window.**
- **QSA layer** (record_qsa.cpp): hc read, then branches forked on side streams so they run concurrently:
  - K and V projections (`dense_proj` int8 TC), each on its own branch;
  - the indexer q/k in one launch, its post, block scores and block top-k;
  - the query projection (in two halves);
  - one fused prelude: K norm + RoPE + KV append + indexer appends for all T rows (`qsa_dec_kv_post`);
  - the chunked attention (`qsa_dec_attn`), whose merge applies the sigmoid gate and writes the q8_1 rows;
  - out projection, hc read, and the same MoE tail as above. About 12-14 launches spread over 3-4 streams.
- **PDL everywhere** (`PdlScope`, launch_pdl). Each chain kernel calls the "launch dependents" signal early, and its
  successor stages constant weights before its grid-dependency wait. That hides launch latency and the tail.
- **Head** (record_head.cpp): hc read for every column in one launch (it writes q8_1/int8 rows), then the screened
  int8 head (see 2d). Then a **greedy argmax on the device** (`sample_tokens`, record_head.cpp:165), written to mapped
  host memory (`m_out_`).
- **Host syncs per window: one** `cudaStreamSynchronize` (execution.cpp:445). The picks are read from pinned mapped
  memory (h_out_), T int32s. **The logits never leave the card on greedy.** For sampled requests, sampling kernels are
  queued after the window and the sync is still single (execution.cpp:428-436).
- **GDN state commit is a separate graph** (`commit_exec_`, commit.cpp:119-300). A window never writes the recurrent
  state except T = 1 in place. The commit replays the kept rows. It is deferred and launched once the next draft's
  kernels are queued, or folded lazily into the next window (`gdn_commit_lazy` on a side stream, capped at half the
  SMs, record_moe.cpp:162-212).
- **Weights prefetched into L2** while waits run: the next layer's projections, hc matrices and router
  (record_moe.cpp:166-200).

**tierlm today** (tierlm q4x_engine.cu:395-560, layer()):
- One graph per width, plus check/accept graphs: good, same idea.
- Per GDN layer, about 13 launches, all on one stream:
  - mixer: k_hc_norm, k_wgemv_epi (down/inject, split-K), k_hc_mix;
  - DeltaNet in: products 1-2;
  - k_gdn (+ k_gdn_conv_commit when not undoing);
  - DeltaNet out;
  - FFN mixer: 3 more;
  - k_router;
  - k_exp_gate_up;
  - k_exp_down.
- QSA layer: about 14.
- About 520 launches per step. PDL is on, but each kernel is a small single-purpose kernel with a full drain between
  them.
- The shared expert rides as an extra slot inside the routed-expert kernels, which is fine.
- The step itself is one graph with one sync. A check returns only the report. Good.

**Gap / what to build:**
- **(1a) Persistent fused hc read.** One CTA per SM working through an item queue with global counters, writing
  `mixed` plus its 8-bit rows. Also fold the previous layer's FFN add and (small T) the expert combine into it, and
  have it prefetch the next read's weights into L2. This replaces 3 launches with 1 per half, 80 per step, and removes
  the split-K part buffers. **Estimate 0.6-1.0 ms/step** (ENGINE_PLAN.md measured norms 0.4 + hc 0.3 + quantize 0.6
  ms on the old path).
- **(1b) Persistent GDN mid chain** (projections → recurrence → out projection as one kernel for T ≤ ~4-8, phases
  through counters). **Estimate 0.3-0.6 ms/step** (30 layers × 3-4 launch gaps and drains of ~3-5 µs each, plus
  better SM fill on the recurrence).
- **(1c) Side-stream concurrency in the graph.** The shared expert at high priority beside the routed experts. QSA's
  K/V/indexer/selection branches beside the Q projection. **Estimate 0.2-0.4 ms/step.**
- **(1d) Defer the GDN commit** out of the check graph, run it lazily beside the next draft on ≤ half the SMs, and
  drop k_gdn_conv_commit from the plain path by writing state in place at T = 1. **Estimate 0.1-0.3 ms/check.**

## 2. Weight formats, repacking, and the matrix kernels for widths 1-16

**What Basalt does:**
- **Dense projections: int8 W8A8 on int8 tensor cores.** Weights are int8 `[out][in]` plus an FP32 per-row scale.
  Activations are q8_1 (int8, one scale per 32 values), produced by the preceding fused kernel rather than a quantize
  launch. The kernel (`dense_tc`, kernels/dense_tc.cu:1-12, dense_tc_dot.cuh:52-57):
  - uses `mma.sync.m16n8k32.s32.s8.s8.s32`, with tiles of 16 weight rows × 8 token columns (`kMaxCols = 8`);
  - is persistent: block b takes tiles b, b+G, ...;
  - streams 512-value K chunks through an S-slot shared-memory ring with 16-byte cp.async, issued S-1 chunks ahead
    across tile boundaries, the first ones *before* the PDL grid-dependency wait (weights are constant);
  - reads the q8_1 columns through L1;
  - has variants chosen by shape (`one` / `tile` / `split2` / `split1`). Each warp of a 16-row m-tile takes a quarter
    of each chunk, and the four partial sums are added in a fixed order;
  - `dense_tc_pair` does two matrices sharing one input in one launch (qkv+z).

  Above 8 columns: `dense_sk` / `dense_tc_wide` (a warp per row, or wide tiles). **Each weight byte is read once per
  window for T ≤ 8, and once per 8-column group above that** (or once for the wide kernels).
- **Hyper-connections: 8-bit rows** (FP8 E4M3 with a BF16 per-row scale in the pack, or `hc8` int8 with an f16 scale
  per 32), read inside the fused hc kernel (section 1). Up slices are copied into shared memory by bulk tensor copies.
- **Head:** int8 rows with a per-row scale, **repacked at load into bit planes** (`i8p_pack`, kernels/i8p_head.hpp).
  Each code is stored as (u = q+128) bits 2-7 in one plane and bits 0-1 in another. The decode head runs in two stages
  (`i8p_vhead`):
  - The screen reads only the 6-bit plane (75% of the bytes) and gets an exact integer interval for every logit.
  - A threshold is set from the K-th best lower bound (K ≤ 64, the request's list length).
  - Only rows whose upper bound reaches the threshold are scored exactly from both planes.

  The top-K is exact. Other logits hold their upper bound. A warp handles a row, the window's activations sit in
  shared memory, and windows go up to 8 columns.
- **Routed experts: NVFP4, W4A16 on f16 tensor cores** (not native FP4 MMA for decode). See expert_tile.cuh:1-20 and
  expert_tma.cuh:1-35.
  - Weights are the M side: 16 rows per warp.
  - Each 36-byte block is decoded straight from shared memory into A-fragment registers. `cvt.rn.f16x2.e2m1x2` turns
    the codes into f16 pairs (sm_120a), and they are multiplied by the UE4M3 sub-block scale converted to f16x2.
  - `mma.sync.m16n8k16.f32.f16.f16.f32`, with tokens as N (8 a fragment).
  - Four FP32 accumulation chains per output, combined in a fixed order, times the expert's FP32 scale.
  - Activations: f16 rows in a "pair" layout (values j and j+8 in one 32-bit word), so the B fragments load as
    16-byte vectors. The small-window gate/up kernel reads the FP32 rows and rounds them to f16 as it stages them.
  - Pipeline (expert_tma.cuh): a persistent grid of min(items, resident blocks). A producer warp group (`PW` warps)
    fills NS shared-memory stages of K = 256 (144 bytes per weight row per stage, plus the entries' activations) with
    16-byte cp.async completing on an mbarrier. Consumer warps (`CW`, 16 rows each) wait on the full barrier, decode,
    run the MMA, and release the empty barrier. The producer runs ahead into the next work item. Weight loads carry
    an L2 evict-first policy.
  - Work item = ROWS weight rows × a tile of up to TT entries of one expert over the whole K.
  - Decode shapes (moe_tile.cu:62-75):

    | Kernel | Consumer warps | Rows | TT | Stages | K a stage | Producer warps | Note |
    |---|---|---|---|---|---|---|---|
    | gate/up, pairs < 256 (`GateUpSmall`) | 4 | 64 (32 gate + 32 up of the same F rows) | 8 | 4 | 256 | 4 | reads FP32 rows; items = tiles × 16 |
    | down (`Down`) | 4 | 64 | 8 | 2 | 256 | 4 | items = tiles × 32 |

    Wider windows go to `GateUpMid` / `GateUp` / `DownWide` with TT = 16.
  - **Each expert weight byte is read once per window per tile of ≤8 entries.** Windows ≤ 16 rarely give one expert
    more than 8 entries, so effectively once per window.
- **Router:** BF16 weights, an FP32 GEMV for all rows in one pass.
- **Load-time repacks:** head → bit planes; hc → 8-bit copies (`hc8_prepare` when the pack has none); embedding gather
  on the device. Everything else is used as stored.

**tierlm today:**
- Every product is `k_wgemv_epi` tier P: a warp per (row, part), a lane per 32-value unit, **dp4a** dots against 8-bit
  `A8g` activations, up to 4 matrices of one type a launch, with epilogues. Tier T (mma_rows.cuh, int8 mma with half
  the A tile zero) is off by default because it is not bit-identical to P.
- Activations are quantized by k_quant / k_hc_norm / k_hc_mix (fused in some places).
- The head is a Q8_0 product over all 248K rows for every column.
- Experts: k_exp_gate_up / k_exp_down are grouped by expert *inside* the kernel. Each block slot (token, pick) does
  the work only if it is the first pair naming its expert, so each expert is read once per window. But the dot is
  still dp4a, scalar per lane, on 8-bit activations. Grids are (F/32, W·8+1) and (E/32, W·8+1), with most blocks
  exiting at once on duplicates.
- No cp.async pipelines, no persistent blocks, no L2 policies.

**Gap / what to build:**
- **(2a) Dense W8A8 int8 tensor-core GEMV/GEMM**, persistent with a cp.async ring, prefetch before the PDL wait, 16
  rows × 8 columns per mma (m16n8k32 s8), one launch for qkv+z.
  - Use our Q8_0 bytes directly. A Q8_0 block's 32 codes are already the int8 A operand. The per-block f16 scale is
    applied to each block's exact int32 dot (Basalt does exactly this for Q8_0, dense_tc.hpp:10).
  - Alternatively repack BF16 to int8-row + FP32 row scale at load. That is 6% fewer bytes and one scale per row, so
    no per-block scale multiply is needed.
  - Make tier T the default for the dense path and give up bit-identity with tier P. Basalt only requires that a
    column's result is independent of T within one kernel family, not P == T.
  - **Estimate 1.0-1.5 ms/step** (dense + hc + head is ~2.3 of the ~2.9 GB). Moving from dp4a P tier (est. 0.8-1.1
    TB/s effective) to a TC ring at ~1.5 TB/s saves ~0.6-0.9 ms on the dense part alone, and more on windows, where
    dp4a's per-column cost grows linearly.
- **(2b) Screened head**: int8 bit planes plus an exact top-K rescore. It reads 75% of the head bytes for greedy
  checks. **Estimate 0.08-0.12 ms/step** (0.51 GB → 0.38 GB). Only worth it after 2a.
- **(2c) NVFP4 expert tiles on f16 tensor cores** with a producer/consumer mbarrier pipeline over the GGUF blocks as
  they are, plus a device-built plan (section 3). **Estimate 0.2-0.4 ms at T = 1, 1.0-2.5 ms on an 8-16 wide check**
  (dp4a decode per column vs. MMA, and the empty-block overhead).

## 3. MoE: router, top-k, grouping, expert kernels, shared expert

**What Basalt does:**
- **Router:** one BF16 FP32-accumulating GEMV over all T rows (the shared-expert gate row rides along as row 257).
  Then `native_router_plan` (kernels/native_router.cu) does softmax and top-8 per row (renormalised by `norm_topk`),
  and in the same launch builds the **plan** for all resident experts (record_layer.cpp:418-425):
  - groups = distinct experts of the window;
  - `start[]` = each group's first entry;
  - `dst`/`tok` = each entry's output row and token;
  - `ptr` = each expert's blob address.
- **Grouping:** the tile kernels walk work items (expert group × tile of ≤ TT entries × row block). `find_tile`
  (expert_tile.cuh:183-206) maps a work-item index to (group, first entry, count) with a warp prefix scan over group
  sizes. **An expert is read once per tile of its entries, so once per window for T ≤ 8.** No block is launched for a
  duplicate pair. The grid is min(work items, resident blocks) and persistent.
- **Expert kernels:** gate/up fused, both read in the same item (rows 0-31 gate, 32-63 up of the same F rows), SwiGLU
  in the epilogue, writing f16 `h` rows. Down reads `h` (f16) and writes FP32 per-entry rows (`parts[t][j]`). The
  expert scale is folded in at the end.
- **Combine:** Σ_j w[t][j]·parts[t][j] + gate_sh[t]·shared[t] in fixed order. For narrow windows it is done inside the
  next hc read, so it costs no launch.
- **Shared expert:** its own 2-3 launches on a highest-priority side stream (gate and up side by side, then down), so
  its blocks get scheduled ahead of the queued routed-expert blocks. Joined before the combine.
- PDL links router → plan → gate_up → down → next hc read. The tile kernels' producers start loading weights before the
  dependency wait.

**tierlm today:** k_router (router + shared gate + top-k in one launch; good). Then k_exp_gate_up / k_exp_down,
grouped in-kernel by first-pair election (good, each expert read once). The weaknesses:
- the dp4a decode;
- (W·8+1) block rows, most of which exit;
- 8-bit activations, so each down needs its activation re-quantized;
- the combine is done by the last block of each 32-row span (a counter), adding into X with the inject weights. That
  is fine and saves a launch.

**Gap / what to build:**
- **(3a) Plan built in the router launch, plus a persistent work-item walk** (prefix scan over group sizes) feeding the
  FP4 tiles of 2c. No empty blocks.
- **(3b) The shared expert on a high-priority side stream** (or kept as a group in the tile walk).
- Estimates are included in 2c. Extra for 3a alone on wide checks: **~0.2-0.4 ms per 16-wide check.**
