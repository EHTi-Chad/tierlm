# Kernel gaps filled for the family lines (wave 7, branch w7-kgaps)

What the library now has for the gaps listed in engine/families/qwen35/KERNELS_NEEDED.md, qwen4exp/README.md and the
w5-ramx / w5-prefill notes, and which family kernel each one replaces. No family file was changed: each swap below is
the family owner's commit. Every new kernel reads the window width from device memory and gives bit-identical results
for widths 1-16 (tests/gaps_emu.cpp). Kernels that were extended keep their old results bit for bit (see "Evidence").

Include `engine/kernels/glue_w7.h` (glue.h + step.cuh, ffn.cuh, ple.cuh, gdn.cuh, and MatView helpers for the new
kernels); attention on tensor cores is `attn_t.cuh`.

## qwen35 / qwen35moe / qwen3next (engine/families/qwen35)

| Family kernel / workaround | Library replacement | Notes |
|---|---|---|
| `q35::Step` | `tlm::Step` (step.cuh) | same fields in the same order (`one[]` included) |
| `k_q35_args` | `k_step_args(st, n_tok, pos0, undo, n_keep)` | same arguments and results |
| `k_q35_embed` | `k_embed_rows` (`embed_rows_args(tok_embd, X, E, 1, tok, &st->n)`) | HC = 1; ids outside the vocabulary give a zero row instead of a read past the table |
| Plain residual adds through WE_INJECT + `Step::one` | `WE_ADD` segment in `k_wgemv_epi(_t)` (uses `X`, `X_stride`) | no multiplier vector load |
| k_exp_down's add with HC = 1 and `one` | `ExpDownArgs::inj = nullptr` (with `X` set): plain add | |
| Dense FFN through k_exp_gate_up / k_exp_down with topk = 0 (item 4) | `k_ffn_gate_up<T>` (P) / `k_ffn_gate_up_t<T>` (T), grid F / 32, then `k_wgemv_epi` WE_ADD on ffn_down | float weights (F16 / BF16 / F32) on the P kernel; `ffn_gu_weights` / `ffn_gu_fused` |
| Shared expert of another type: products + `k_q35_swiglu_q` + down + `k_q35_ffn_add` (item 5) | `k_exp_gate_up_mx<T, TS>` + `k_exp_down_mx<T, TS>` (P) or `_t_mx` (T): one launch each, gated combine as today | `exp_shared_mx` sets the shared width too (Fs, act_stride; gate/up grid `exp_gu_blocks`); TS without shared-memory code books (not IQ1/IQ2/IQ3) |
| Qwen3-Next ssm_ba: 2 x Hk WE_STORE segments (item 7) | one WE_STORE segment over the whole ssm_ba matrix + `GdnArgs::ba_khead = 1` | k_gdn reads [R betas \| R alphas] per key head itself |
| Per-layer commit: `k_gdn<false,true>` + `k_gdn_conv_commit` per DeltaNet layer | `k_gdn_commit_all(table)`, grid (max Hv, 5, layers), 128 threads | table of `GdnCommitLayer` in device memory (`gdn_commit_layer`); same state bit for bit |
| Text-only positions; image steps sent to ggml (item 9) | `AttnPrepArgs::mpos / mpos_stride / msec[4] / mrope_inter = 1` | Qwen3.5 / 3-VL interleaved sections (ggml's IMROPE); equal parts = plain NeoX bit for bit |
| Prompts through 16-token windows (item 11) | `k_attn_t<HD, KV>` (f16 tiles) or `k_pf_attn` (P) for attention | family wiring |

Not done here: item 6 (`RouterArgs::wg_type`, a float shared-gate row with a quantized router) and item 8 (load-time row
permutation of old ssm_in: a loader repack, not a kernel).

## qwen4exp (engine/families/qwen4exp)

| Family kernel | Library replacement | Notes |
|---|---|---|
| `q4x::Step` | `tlm::Step` | q4x::Step is the first 5 fields of tlm::Step; tlm::Step adds `one[16]` |
| `k_args` (6th argument unused) | `k_step_args` (5 arguments) | |
| `k_keep_commit` | `k_step_keep(st, &rep->n_keep, 1)` | |
| `k_step_next` | `k_step_next(st, 1)` | moves every pos[c], not only pos[0] (width-1 chains read pos[0] only) |
| `k_embed` | `k_embed_rows` (HC copies; `Y` = a second plain copy, e.g. the MTP block's embedding input) | |
| `k_quant` | `k_a8_cols(x, xs, k, out, os, &st->n)` | equal to a8_quant bit for bit (tested) |
| `k_ple` | `k_ple` (ple.cuh), `PleArgs::n_dev = &st->n`, `undo_dev = &st->undo` | same arithmetic, line for line |
| `k_plecommit` | `k_ple_commit(state, g, C, SL, &st->n_keep)` | |
| `k_swiglu_quant` + products + `k_add_inject` for a shared expert of another type | `k_exp_*_mx<T, TS>` (NVFP4 file: `<T_NVFP4, T_Q8_0>`) | sigmoid gate and inject as k_exp_down's combine |
| `k_swiglu_quant` for the MTP block / drafter dense FFN | `k_ffn_gate_up` with `mul_mode = FFN_MUL_SIG` (gated) or none | the products' scale folded before rounding, as k_swiglu_quant did |
| per-layer `k_gdn<0,1>` + `k_gdn_conv_commit` in accept | `k_gdn_commit_all` | |
| mailbox (w5-ramx) RAM picks run as an extra shared-expert group | `k_mbx_post` writing -2 for RAM / skipped picks (mailbox.cuh change, its owner's) and `ExpDownArgs::no_combine = 1` | experts.cuh now leaves `sel < -1` pairs alone and, with no_combine, skips its counters and combine; -1 keeps today's meaning |

Kept in the family: k_gather_rows, k_pick_short, k_pick_last, k_mtp_in, k_add_copies, k_to_f32 (no second user yet).

## Other families

- Dense families (llama, qwen2, qwen3, gemma3/4, flint, ...): `k_ffn_gate_up` + `WE_ADD`; Gemma: `FFN_GEGLU` (gelu, tanh
  form) and `EmbedRowsArgs::scale = sqrt(E)`.
- Prompt attention on tensor cores (w5-prefill's ask): `k_attn_t<128|256, KV_F16|KV_Q8_0>`, same `PfAttArgs` as
  `k_pf_attn`, grid (ceil(N G / rows), n_kv), rows = 64 (HD 128) / 32 (HD 256), 32 x NW threads, ~35-41 KB static
  shared memory. Dense span only (as k_pf_attn). Not bit-identical to tier P (f16 Q / P / tile sums): 1.7-5.4e-4 of
  the output's size against a double reference (P: 2-3e-7).

## Evidence (host emulation on this box; no GPU)

- `make test-gaps` (tests/gaps_emu.cpp): 41/41 with QUICK=1, 65/65 in full; references in double; widths 1-16
  bit-identical for every kernel; mixed experts: NVFP4 + Q8_0 shared (F 256/256, 256/512), Q4_K + Q8_0 (256/256,
  256/128), IQ2_XS + Q6_K, Q4_K + BF16; the mixed launch equals the plain kernels bit for bit when the types agree.
- Bit-identity of the extended kernels (wgemv_epi, experts, gdn, conv commit, attn prep): tests/golden_emu.cpp hashes
  116 outputs (8 formats, P and T, inject / store modes, -1 picks, widths 16/5/3/1) built against 248a3eb's headers and
  this tree: identical (`make golden-check GOLDEN_OLD=<old engine/>`). kernels_emu (QUICK): 85/85, output identical
  line for line to 248a3eb's.
- Not re-run: mailbox_emu (tests/mailbox_test.mk; it needs the CPU worker library built). experts.cuh's paths it uses
  (`sel = -1` as an extra shared group, combine) are in golden_emu and unchanged.
- No GPU here: the f16 tile's lane layouts are untested on hardware. tests/kernels_gpu.cu (`make gpu-test`, the first
  GPU job) now also checks the f16 tile exactly on small integers; run it before using k_attn_t.

## Compile checks, registers and spills

`make check-cuda` (clang 18 -> CUDA 12.8 ptxas; sm_120 from sm_90 PTX) and `make check-hip` (clang -x hip, shim) pass for
all five check files (compile_check, _w3, _t, _gaps) on sm_75/86/89/120 and gfx1100/1101/1102/1200/1201.

New kernels (compile_check_gaps.cu, 116 instantiations a target): **0 spills on sm_75, sm_86, sm_89, sm_120** (after
`TLM_LB1` = `__launch_bounds__(n, 1)` on the P kernels; without it ptxas held k_ffn_gate_up at 80 registers with 4-48 B
of spills). Highest registers:

| Kernel | sm_75 | sm_86 | sm_89 | sm_120 | gfx1100 VGPR (waves) | gfx1201 VGPR |
|---|---|---|---|---|---|---|
| k_ffn_gate_up (P, worst format) | 142 | 143 | 143 | 149 | 81 (Q8_0, 16) | |
| k_ffn_gate_up_t | 81 | 64 | 64 | 64 | | |
| k_exp_*_mx (P, worst pair) | 145 | 145 | 145 | 161 | 84-86 (NVFP4+Q8_0, 16) | |
| k_exp_*_t_mx | 79 | 64 | 64 | 72 | 78-80 (10-11) | |
| k_attn_t 128 / 256 | 126 / 195 | 130 / 190 | 122 / 190 | 120 / 196 | 182-189 (3) / 233 (2) | 152-157 / 210 |
| k_gdn_commit_all | 96 | 96 | 96 | 96 | 85 (16) | |
| k_ple | 60 + 192 B stack | 64 + 192 | 64 + 192 | 64 + 192 | 36 + 208 B scratch | |

k_ple / k_ple_commit keep the family's 48-float history array in local memory (stack / scratch), as before. On AMD the
only scratch users are those two and k_embed_rows (deq's switch). 96 f16 WMMA instructions in k_attn_t on each AMD
target; mma.sync f16 in the CUDA SASS.

Existing kernels after the option changes (sm_120, ptxas 12.8, against 248a3eb's headers): the same kernels spill (16 in
_w3, 21 in _t); amounts moved in 13 k_wgemv_epi_t formats (9 went 4 -> 8 B, NVFP4 0 -> 8 B; IQ3_S 4 -> 0, IQ2_S 8 -> 0, one 8 -> 4)
and k_exp_gate_up_t<IQ3_XXS> 0 -> 4 B (the extra WE_ADD case and the refactored bodies change register allocation, not
arithmetic). Measure before deciding on launch bounds for line m's kernels; `TLM_LB1` removed every spill in the new ones.

## Open

- RouterArgs::wg_type (qwen35 item 6); loader repacks for old ssm_in (item 8).
- k_attn_t: dense span only (QSA-selected spans still go through k_attn); 2-3 waves a SIMD on AMD at HD 256.
- mailbox.cuh still writes -1 for RAM picks: switch k_mbx_post to -2 and set no_combine (its owner's change).
- On a card: kernels_gpu (f16 tile), then k_attn_t against k_pf_attn on real prompts.
