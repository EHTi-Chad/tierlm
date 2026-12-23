# engine/kernels: kernel library, tiers P and T (wave 2 line c; wave 3 line m: Qwen4's window kernels)

| File | What |
|---|---|
| ../quant.h | GGUF formats: 29 types (adds IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, TQ1_0, TQ2_0, Q1_0, Q2_0); host/device `deq` |
| ../wdot.cuh | every block format as one shared form `Dq` (16 int8 codes + d + m, scales after the integer dot) for tiers P and T; dp4a half-unit dots; register 16-entry tables; IQ code books in shared memory |
| ../gpu.h | CUDA/HIP from one source: runtime names, wave size guard, shuffles/reductions, byte select, PDL, cp.async, bulk copies (sm_90+), one int8 tile MMA (mma.sync sm_75/sm_80+, WMMA gfx11/gfx12), one f16 tile MMA with f32 sums (w7: m16n8k16 sm_80+, m16n8k8 sm_75, WMMA f16 gfx11/gfx12) |
| iq_grids.h | IQ code books, 16 bits a row (generated: tools/gen_iq_grids.py) |
| wgemv.cuh | P-tier window product: 1-16 token columns x one weight matrix, any format, 8-bit activations; host-emulated build |
| kemu.h | host emulation of whole kernels: a fiber per GPU thread, warp/block barriers, shuffles in the GPU's order |
| kcommon.cuh | shared pieces: shared-memory spelling, silu/sigmoid/softplus, block sums, `a8_put`, f16 / q8_0 context-memory stores, `WLane<T, GW>` (per-lane window product for GW-lane groups, unit ranges, per-token offsets), `lane_pick` |
| wgemv_epi.cuh | K4: up to 4 matrices of one format on one input, epilogues store / silu / 2 sigmoid / split-K part / inject into the HC copies / DeltaNet conv over the window; `k_gdn_conv_commit`; tier T `k_wgemv_epi_t` |
| router.cuh | K10: router product (+ shared-expert gate row) and top-k in one launch; softmax (qwen) or sigmoid + bias |
| hc.cuh | K3: `k_hc_norm` (per-copy RMS norm -> floats + 8-bit), `k_hc_mix` (silu(down parts), up read once for the window, sigmoid-gated mean -> h; inject shares) |
| experts.cuh | K11/K12: grouped by expert inside the kernels (each picked expert read once for its tokens), shared expert as a 9th slot, SwiGLU, down + combine by the last block; tier T variants |
| mma_rows.cuh | tier T core: 16 rows x 16 tokens a warp on int8 tiles (mma.sync / WMMA), every format through `Dq` |
| attn.cuh | K7/K8/K9: attention prep (q/k norms, partial NeoX rope, f16 or q8_0 cache, QSA indexer + block keys), QSA score / select (ascending, deterministic), decode attention in 32 parts, combine x sigmoid(gate) |
| gdn.cuh | K5/K6: gated DeltaNet window step (memory untouched) with the gated norm, commit of the accepted tokens (= a plain step, bit for bit) |
| step.cuh | (w7) `Step` (the window's numbers every family wrote), `k_step_args` / `k_step_keep` / `k_step_next`, `k_embed_rows` (embedding rows on the card, any format, HC copies), `k_a8_cols` |
| ffn.cuh | (w7) dense gated FFN: `k_ffn_gate_up` (P) / `k_ffn_gate_up_t` (T), SwiGLU or GeGLU, per-token multiplier; the down product is wgemv_epi's `WE_ADD` / `WE_INJECT` |
| ple.cuh | (w7) the n-gram block (K2, Qwen4's PLE) and its commit, moved from the qwen4exp family |
| attn_t.cuh | (w7) `k_attn_t`: causal attention on the f16 tensor cores (gpu.h's f16 tile), prompts and dense decode windows |
| attn_r.cuh | `k_attn_r`: a prompt's attention with queries, weights and outputs in registers (NVIDIA sm_80+) |
| glue_w7.h | (w7) MatView helpers for the kernels above, mixed-type shared expert, the one-launch commit table |
| GAPS_DONE.md | (w7) which family kernel each new library kernel replaces |
| glue.h | X11: `MatView` -> kernel arguments (`mat_ok`, `wgemv_args`, `wseg`, experts / router / mixer weights); `kWinMax == kWidestWindow` |
| tests/ | fixtures, CPU parity of all formats, host-emulated window parity, the window kernels in host emulation (kernels_emu.cpp), compile checks, HIP shim |
| tools/ | gen_iq_grids.py; ptxas_regs.py and amdgpu_regs.py (registers / spills per kernel); amdgpu_report.py (VGPR/SGPR/scratch/LDS/occupancy/WMMA per kernel, `make check-rocm`); gfx12_isa_bc.sh |
| AMD_STATUS.md | what runs on RDNA3/RDNA4 today, what falls back, what to measure on a card first |

Run: `make test`, `make test-gaps` (wave 7 kernels), `make golden-check GOLDEN_OLD=<old engine/>` (needs Python with gguf + numpy; QUICK=1 for fewer expert formats), `make check-cuda CUDA128=...`,
`make check-nvcc`, `make check-hip`, `make regs`, `make referee`. Or the CMake project here (`ctest`).

## Notes for the integrator

- The referee's fixture generator (rebuild/referee/parity/gen_fixtures.py) leaves out Q1_0 (gguf-py 0.19 can't decode
  it), doesn't know Q2_0, and writes IQ1_M blocks whose spread-out f16 scale is sometimes inf/NaN (768 numbers skipped).
  tests/gen_fixtures.py fixes all three (own reference decoders for Q1_0/Q2_0 from the format definitions); copy that
  into the referee. The referee's parity_cpu.cpp builds unchanged against these headers: 27/27 pass on its fixtures,
  29/29 on ours.
- `row_half<T>(row, hu, a)` keeps its 3-argument form (global code books, slow); kernels pass a `Tabs` in shared memory.
- `TLM_NO_LAUNCH` leaves out the host launch helpers (device-only builds, clang CUDA checks).
- NVFP4's per-tensor FP32 scale: `WgemvArgs::scale`, applied once per output.

## Qwen4 step on these kernels (for the family port, wave 3 line h)

Every kernel reads the window width n (1..16) from device memory; outputs are bit-identical for any n. Token columns are
laid out `[c][...]` with explicit strides. 8-bit activations (`A8g`) everywhere a product reads its input.

Per layer, window of n tokens (X: [n][HC][E] floats):

1. `k_hc_norm` (grid HC x 16) -> xn, xq.  `k_wgemv_epi` WE_PART on the mixer's di tensor (rows rank + HC, `parts` = 4,
   scale 1/HC unless pre-scaled) -> sd / inj parts.  `k_hc_mix<up type>` (grid E/32, smem `hc_mix_smem`) -> h, hq, injf.
2. GDN layer: `k_wgemv_epi` on hq with segments qkvz (WE_CONV: rows < cd convolve, raw kept) and ba (WE_STORE).
   `k_gdn<true,false>` (grid Hv x 4) -> o and the gated norm's 8-bit oq (plain decode: `<true,true>`).
   `k_wgemv_epi` WE_INJECT on ssm_out (folds the output into X with injf).  After acceptance: `k_gdn<false,true>`
   and `k_gdn_conv_commit` with the accepted count (both read it from device memory).
   Attention layer: `k_wgemv_epi` WE_STORE on q+gate, k, v, indexer q, indexer k (one launch if one type).
   `k_attn_prep` (grid nh + nkv + 1 x 16, hd threads), `k_qsa_score` + `k_qsa_select` (grid 16, 1024 threads),
   `k_attn<256, KV_F16 / KV_Q8_0>` (grid nkv x 32 x 16), `k_attn_comb` (grid nh x 16) -> oq; `k_wgemv_epi` WE_INJECT on wo.
3. `k_hc_norm` + mixer as 1. (ffn), then `k_router<router type>` (any grid; the last block picks; shared gate row in the
   same launch), `k_exp_gate_up<T>` (grid F/32 x (16 topk + 1)) and `k_exp_down<T>` (grid E/32 x (16 topk + 1); adds into
   X with injf). Tier T (`*_t`, int8 tiles) for windows of about 4+ tokens; P for plain decode.

Scratch the family owns: router logits [16][ne+1], counters (router 1, experts E/32, GDN Hv; zero at start, kept zero by
the kernels), yd [16][topk+1][E], attention parts [16][nh][32][hd] + 2 x [16][nh][32], QSA scores [16][cells/R].

Not here yet: the head's pick partials (K13), the DFlash drafter (K15), persistent stage-2 kernels, tier B; QSA-sparse
T-tier attention. (Wave 7 added the PLE block, the one-launch GDN commit, the mixed-type shared expert, the dense FFN,
M-RoPE and the f16 tile attention: GAPS_DONE.md.)
