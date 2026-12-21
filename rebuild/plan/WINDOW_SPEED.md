# Window speed (wave 8, window kernels): what a w-token check reads, and what changed

Model: Qwen4-35B-A3B, NVIDIA NVFP4 GGUF as tierlm loads it (BF16 matrices read as Q8_0 by bf16_q8; experts NVFP4).
Nothing here has run on a card. Numbers are bytes from the shapes in rebuild/kernels/QWEN4_DECODE_BUDGET.md.

## Bytes from VRAM per window

The engine read each weight byte once per window even before this wave. Dense products already applied every column to
each decoded weight, and the experts were already grouped by expert inside the kernels. So DRAM bytes did not change.
What changed is how long the kernels wait (serial load rounds), how much L1/L2 traffic the activations make, and which
units do the arithmetic.

Assumption: neighbouring tokens share 3 of their 8 experts, so a window picks 8 + 5(w - 1) distinct experts a layer.

| w | dense + head + shared expert (MB) | routed experts (MB) | total (MB) | x one token |
|---:|---:|---:|---:|---:|
| 1 | 2,706 | 566 | 3,272 | 1.00 |
| 2 | 2,706 | 920 | 3,626 | 1.11 |
| 4 | 2,706 | 1,628 | 4,334 | 1.32 |
| 8 | 2,706 | 3,044 | 5,750 | 1.76 |

With random picks (no sharing) the routed part is 1,114 / 2,157 / 4,040 MB at w = 2 / 4 / 8.

## Activation reads per window, dense part (L1/L2 traffic, not DRAM)

| w | before (tier P: each row re-reads each column's 36 B a unit) | 6f319b5 (row pairs) | 8db359a (Q8_0 tensor cores: per 16-row tile) |
|---:|---:|---:|---:|
| 1 | 2.9 GB | 1.4 GB | 0.18 GB |
| 2 | 5.7 GB | 2.9 GB | 0.36 GB |
| 4 | 11.5 GB | 5.7 GB | 0.72 GB |
| 8 | 22.9 GB | 11.5 GB | 1.4 GB |

Serial rounds of activation loads per weight unit: before, w rounds (one per column, each behind its own branch). After
fc460fe, 1 + log2(w) rounds for tier P. With the tensor-core product, one round per block for all columns.

## What changed (commits on w8-window)

| Commit | Change | Proof |
|---|---|---|
| fc460fe | tier P column groups without branches (every product, router, FFN, mixer) | window_golden: 1234 outputs bit-identical to 62243a6 |
| 98a4bc9 | experts' group found by warp ballots (was one thread scanning the picks) | bit-identical |
| 6f319b5 | two rows a warp share activation loads; experts' gate+up in one pass; down 4 rows a pass | bit-identical; sm_120 kernels with spills 16 -> 4 |
| 8db359a | Q8_0 products on int8 tensor cores (wtc.cuh): persistent, 8-stage cp.async ring, weights prefetched before the PDL wait | widths 1..16 bit-identical per token; error vs double equal to or below tier P's; qwen4exp emu_test all ok. **5090: slower (plain step 7.29 ms vs 5.90): off by default since 5f3c68d (TIERLM_Q4X_TC=1)** |
| 5f3c68d | experts on int8 tensor cores (wexp_tc.cuh), behind TIERLM_Q4X_TC=1 | widths bit-identical per token; error vs double as tier P |
| 425b94c | float router rows: 4 numbers a step, columns grouped (was 64 x W dependent load rounds a row); products prefetch rows into L1 | bit-identical |
| da8c3de | tier-P experts prefetch all of a warp's rows at once | bit-identical |
| 18a5eab | mixer epilogue columns grouped (the mixers grew 0.76 -> 1.37 ms from W = 1 to 8) | bit-identical |
| a2436c2 | DeltaNet window step: per-token prep off the serial chain, gated norm a warp a token; QSA selection with block scans (was ~30 us serial per attention layer past the budget) | bit-identical |

## First 5090 measurements (Dec 21, before 425b94c)

Plain step 5.90 ms (tier P). Per stage at W = 1 -> W = 8: router+top-k 0.58 -> 2.02, experts 1.11 -> 2.20, mixers
1.50 -> 2.69, DeltaNet core 0.31 -> 0.74, DeltaNet in 0.63 -> 0.74, head 0.32 -> 0.33 ms. The head (1.70 TB/s) and
DeltaNet in (1.28 TB/s) were already near bandwidth. The stages that grew with W were per-column serial loops: the
router's float path, the mixer epilogue, and the DeltaNet per-token prep (fixed in 425b94c, 18a5eab and a2436c2).
Experts at W = 8 are about 78% of their byte floor (about 43 distinct experts a layer, 3.0 GB).

Why k_wq8_tc lost at W = 1 (from the code; no counters): 16-row tiles over all of K with at most 2 blocks an SM leave
the small matrices with fewer items than SMs (DeltaNet out: 128 items), and 4 warps a block stage every block through
shared memory with warp barriers. To use tensor cores well it needs split-K chosen from the shape (at least 4 x SMs
items, a ticketed in-order sum), fragments loaded straight from the ring, and 8+ warps an SM.

## Still to build

- NVFP4 experts on f16 tensor cores (BASALT_METHODS item 3). FP4 codes go straight into fragments, with weights on M
  and tokens on N, behind a multi-stage pipeline and a device-built expert plan. The GGUF's 36-byte blocks need no
  repack.
- Hold the head's and the mixers' activations in shared memory across a block's tiles.
- Screen the head with bit planes (item 2b).

## What to time on the card

Build w8-window and run Y1/Y2 with TIERLM_ENGINE=2. Then:

1. Compare tok/s with `TIERLM_Q4X_TC=1` (the default) and `TIERLM_Q4X_TC=0`.
2. Run nsys on a 2-minute reply and record per-kernel time for k_wq8_tc against k_wgemv_epi<8>, plus k_exp_gate_up<40>,
   k_exp_down<40>, k_gdn<1,0>, k_qsa_select, k_router and k_hc_mix. Do this at check widths 1, 2, 4 and 8 (window
   graphs record one width each).
3. Check effective bandwidth: bytes of each k_wq8_tc launch (rows x row bytes) divided by its time. Target 1.5 TB/s or
   more on the large launches (GDN in, attention in, head).
4. Check the ratio: one w = 5 check against one plain step. The target is under 1.5x.
