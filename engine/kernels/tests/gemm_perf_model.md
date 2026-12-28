# Prompt reading (prefill) kernels: performance model and precision choices

Compartment 5, Dec 20, 2026. Kernels: `gemm.cuh`, `prefill_moe.cuh`, `prefill_attn.cuh`, `prefill_gdn.cuh`. Tests:
`make -f tests/gemm.mk test check-cuda check-hip regs`. Nothing here has run on a GPU. Every number below is a
model, so the first GPU run can be judged against it.

## 1. Activation precision per tier (decided)

| Tier | Products | Activations | Why |
|---|---|---|---|
| P (every card) | dp4a / v_dot4 | 8-bit, one scale per 32 (A8, as decode) | exact integer dots; the parity baseline; T and P outputs are bit-identical (tested) |
| T (sm_75+, gfx11/12) | int8 MMA (mma.sync, WMMA iu8) | A8 | same rounding as decode, so a prompt read in one go matches a token-by-token read up to the order of the sum. Basalt measured 8-bit = 16-bit activations (KLD 0.0713 vs 0.0708) |
| B (sm_120) | int8 MMA, BN 128, PDL | A8 | int8 MMA runs at the FP8 rate on sm_120 and is exact here. FP8 activations would cost 4 bits of mantissa for no speed gain. NVFP4's block-scaled FP4 MMA needs FP4 activations (W4A4). Basalt measured W4A4 on long prompt reads at KLD 0.0611 against 0.0537 with 16-bit activations. That is +14%, so it stays **off** until tierlm's own KLD harness accepts it (section 5) |
| attention | FP32 SIMT over the f16 / q8_0 cache | FP32 q, cache as stored | the same maths as decode (k_attn) |
| DeltaNet | FP32 | FP32 | the same maths as decode (k_gdn), in the chunked form |

## 2. Work in Y1's prompt (Qwen4-35B-A3B, about 1,800 tokens)

Shapes come from rebuild/kernels/QWEN4_DECODE_BUDGET.md. MAC = multiply-accumulate.

| Part | MAC a token | x 1,800 tokens |
|---|---|---|
| GDN projections (30 layers: qkvz 12,288 x 2,048, ba, out 2,048 x 4,096) | 1,011 M | 1.82 T |
| Attention projections (10 layers: q+gate, k, v, indexer, out) | 286 M | 0.51 T |
| Routed experts (40 layers x 8 picks x 3.15 M) | 1,007 M | 1.81 T |
| Shared expert + router (40 layers) | 147 M | 0.27 T |
| Hyper-connection mixers (81 x 4.2 M) | 343 M | 0.62 T |
| Attention (10 layers, dense, mean span 900 cells, 16 heads x 256) | 74 M | 0.13 T (FP32) |
| DeltaNet chunked (30 layers x 32 heads) | 63 M | 0.11 T (FP32) |
| **Total** | **2.93 G** | **5.3 T MAC = 10.5 TFLOP** |

Weights read once: routed experts 32.2 G parameters at 4.5 bits = 18.1 GB; dense layers about 1.8 G at Q8_0 = 1.9 GB.
That is 20 GB, or 11.2 ms at 1,792 GB/s. Every expert is hit (about 56 tokens each), so the experts must be read in full.
The dense matrices are re-read once per 64-column tile (28 tiles). The grid runs column tiles fastest, so those re-reads
come from L2 (96 MB; one layer's dense weights are at most 27 MB).

The budget: 12,000 tok/s (Basalt) is 150 ms. The 85% bar (10,200 tok/s) is 176 ms. tierlm today (ggml) does 10,315 tok/s,
or 174 ms.

## 3. The product kernel's cost (gemm.cuh)

Peak rates assumed for the RTX 5090. These are spec-sheet values I have not checked on a card: int8 dense 838 TOPS
(419 T MAC/s); FP32/INT32 104.8 T op/s (170 SMs x 128 lanes x 2.41 GHz); 1,792 GB/s.

Cost of each 32-number unit of K, for a 64-row x BN-column tile:
- **Tensor**: 64 x BN x 32 MAC. Formats with a scale every 16 numbers (NVFP4, Q6_K, Q2_K, Q3_K, IQ2_XS, IQ2_S, IQ1_M)
  run two products with half the K zeroed, so they pay twice the tensor work.
- **Epilogue** (FP32/INT pipe), per output per unit: int to float by the exponent trick (1 IADD + 1 FADD), then
  1 FMUL + 1 FFMA. That is 4 ops (0.125 per MAC), or 7 ops (0.22 per MAC) for 16-scale formats, and +1 or +2 for offset
  formats. The quarter-rate I2F convert would have cost about 50 ms on Y1; the exponent trick removes it.
- **Decode**: 128 half units at about 40 instructions each, spread over BN columns. That is 0.04 op per MAC at BN 64.

For Y1 at full issue: the tensor part is 1.81 T MAC of NVFP4 experts x 2 plus 3.2 T MAC of Q8_0, over 419 T MAC/s =
**16.3 ms**. The ALU part is 5.0 T MAC x about 0.2 = 1.0 T op, over 104.8 T op/s = **9.6 ms**. The two pipes overlap. At an
assumed 40-55% of peak for a hand-written kernel with 8-16 warps an SM: **30-45 ms for every product of the prompt**
(section 4 itemises 35.5 ms).

Occupancy (tests/gemm_regs.txt, sm_120): Q8_0 BN 64 uses 128 registers, 4 blocks = 16 warps an SM. NVFP4 / Q6_K / Q4_K
BN 64 use 168, 3 blocks = 12 warps. BN 128 gives 1-2 blocks of 8 warps. Use BN 64 on the 5090 unless BN 128 measures
faster. Spills: none at BN 64 except 24 bytes on Q4_1 / Q5_1 / Q4_K / Q5_K. BN 128 spills 72-124 bytes (L1).

## 4. Expected time on Y1 (RTX 5090), kernel by kernel

The first GPU run passes if each line is within 1.5x of its "expected" value. A line over 2x is a bug or a bad
assumption to chase before tuning anything else.

| Kernel (launch) | Per launch on Y1 | Launches | Expected total | Floor (peak) |
|---|---|---|---|---|
| k_gemm Q8_0, GDN qkvz (M 12,288, K 2,048, N 1,800) | 0.25 ms | 30 | 7.5 ms | 3.2 ms |
| k_gemm Q8_0, other dense (GDN out and ba, attention, shared, mixers, router: 1.86 T MAC) | | ~390 | 10 ms | 4.4 ms |
| k_gemm NVFP4 grouped gate+up (14,400 columns x 1,024 rows x 2,048) | 0.30 ms | 40 | 12 ms | 5.8 ms |
| k_gemm NVFP4 grouped down (14,400 x 2,048 x 512) | 0.15 ms | 40 | 6 ms | 2.9 ms |
| k_moe_count + k_moe_fill (256 blocks, 14,400 pairs) | 0.01 ms | 80 | 0.8 ms | |
| k_moe_swiglu (reads 59 MB, writes 11 MB) | 0.05 ms | 40 | 2 ms | 1.6 ms |
| k_moe_combine (reads 118 MB of down outputs) | 0.08 ms | 40 | 3.2 ms | 2.6 ms |
| k_pf_attn (450 blocks, 13.3 G MAC FP32) | 0.6 ms | 10 | 6 ms | 2.5 ms |
| k_pf_attn_prep + k_pf_qsa_bkeys | 0.02 ms | 20 | 0.4 ms | |
| k_pf_gdn_conv + conv_state (8,192 channels) | 0.04 ms | 60 | 1.2 ms | |
| k_pf_gdn_prep (32 heads x 57 chunks) | 0.03 ms | 30 | 0.9 ms | |
| k_pf_gdn_scan (128 blocks, 57 chunks in order, about 2 us a chunk) | 0.12 ms | 30 | 3.6 ms | |
| k_pf_gdn_norm, k_a8_rows | 0.01-0.03 ms | ~150 | 2 ms | |
| **These kernels** | | | **~56 ms** | ~23 ms |
| Not in this compartment: HC norm/mix passes over X (1,800 x 4 x 2,048 floats = 59 MB, several passes a block), router top-k, embedding, launches | | | 15-30 ms (estimate) | |
| **Prompt total** | | | **70-85 ms = 21,000-26,000 tok/s** | |

The model leaves about 1.8x headroom under the 150 ms of 12,000 tok/s. It gives the same answer at 85% of Basalt
(176 ms). So W4A4 is not needed to reach the target. If the first run lands above 150 ms, check these in order:
GEMM efficiency (Nsight: tensor-pipe busy %), the MoE intermediates (section 5), then the GDN scan latency.

## 5. Next levers (none needed for the model's numbers; listed by size)

1. **Fuse SwiGLU into the gate+up epilogue.** Put gate row f and up row f in the same tile and write 8-bit act directly.
   Saves the 59 MB round trip a layer, about 2.5 ms.
2. **Down outputs per token tile.** Keep yd in f16, or have the down kernel write each token's 8 picks next to each
   other so the combine reads in order. Saves about 2 ms.
3. **Attention on tensor cores.** f16 MMA for q.k and p.v: about 6 ms becomes about 2 ms. This needs an f16 tile in
   gpu.h, which is not this compartment's file.
4. **DeltaNet chunk of 16 on tensor cores** (Basalt's choice): the scan becomes about 1.5 ms.
5. **W4A4 for experts on sm_120a** (kind::mxf4nvf4 block-scaled MMA, scales applied by the hardware): roughly halves the
   expert products (Basalt: about 2x prompt speed), costing KLD +0.0074 on long reads. Only behind a setting, only with
   tierlm's own KLD measurement, and only if 1-4 are not enough.
6. QSA-sparse prompt attention for prompts over 2,048 cells. The dense kernel covers Y1. Longer prompts need each query's
   selection (Basalt: 8 adjacent queries walk the union of their blocks).

## 6. How the family uses these (Qwen4 layer, prompt of N tokens)

All sizes are runtime. Columns are tokens; the first launch writes A8 inputs with `k_a8_rows` where a float output feeds
a product.

- **GDN layer**:
  1. `k_gemm` qkvz + ba (Q8_0, N columns), then `k_pf_gdn_conv` and `k_pf_gdn_conv_state`.
  2. `k_pf_gdn_prep` (grid Hv x chunks), `k_pf_gdn_scan` (grid Hv x 4, writes the memory), `k_pf_gdn_norm` (gives oq).
  3. `k_gemm` out.
- **Attention layer**:
  1. `k_gemm` q+gate, k, v, indexer.
  2. `k_pf_attn_prep` (grid nh + nkv + 1 x N), `k_pf_qsa_bkeys`, `k_pf_attn<256, KV>` (grid ceil(N / 8) x nkv; gives oq).
  3. `k_gemm` out.
- **MoE**:
  1. Router: `k_gemm` F32/Q8_0, then the family's top-k to sel and wsel.
  2. Plan: `k_moe_count`, `k_moe_fill<BN>`.
  3. `k_gemm` grouped gate_up (`in_idx` = pos_tok, `exp_scale` = per-expert NVFP4 scales), then `k_moe_swiglu`.
  4. `k_gemm` grouped down.
  5. Shared expert: `k_gemm` x 2 + `k_moe_swiglu`.
  6. `k_moe_combine` (adds into X with inj, or stores).

Scratch: ctl Hv x chunks x 2,112 floats, plus MoE gu [N*topk][2F], act, yd [N*topk][E], and the plan.

## 7. What was verified here, and what was not

- Host emulation (`gemm_emu`, 41 checks):
  - All 29 formats against a double reference (relative error <= 2.5e-7). T = P bit for bit. BN 32 / 64 / 128 bit for
    bit.
  - Grouped MoE: plan exact, outputs within 2.5e-7 of the reference, identical across tile widths and tiers.
  - Attention against the decode kernels: identical cache bytes; outputs within 1.5e-7, with one or two pieces of prompt.
  - DeltaNet chunks against the decode kernel: 3.4e-7 on outputs and 4e-7 on the memory, for strong and weak decay; the
    convolution is exact.
- Compile checks: sm_75 / 86 / 89 / 120 (ptxas 12.8) and gfx1100-1201 (clang, HIP shim). No spills on AMD.
- Host pass with the launch helper `gemm_launch`: syntax-checked only (`check-host`, clang against the CUDA 12.8 headers).
- Not verified: speed on any card; nvcc and hipcc builds (no toolkit here); real Qwen4 weights.
