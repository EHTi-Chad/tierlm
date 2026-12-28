# AMD readiness of the new engine (RDNA3 / RDNA4), Dec 20

Targets (rebuild/plan/PLAN.md): RX 7700/7800/7900 = gfx1101/gfx1101/gfx1100 (RDNA3; gfx1102 = RX 7600 is in the list
too), RX 9060/9070 = gfx1200/gfx1201 (RDNA4). Goal Y8: Qwen4 Q4_K_M, 128K, 8-bit context memory, 16 GB card, 60+ tok/s.

**Dec 22:** the whole Windows program, with this step in it, builds with ROCm 10's own compiler for gfx1201 (portable, ggml's
AMD engine as `ggml-hip.dll`), and `scripts\package-preview-amd.bat` makes the tester's zip.

**Nothing has run on an AMD card yet.** Everything below comes from compilers on a machine with no GPU: clang 18 with
real HIP headers and device libraries (Ubuntu 24.04's HIP 5.7.1, plus gfx12 ISA constants made by
tools/gfx12_isa_bc.sh), and Ubuntu's hipcc 5.7 (clang 17) for gfx1100. That isn't the latest ROCm. Repeat it with
ROCm's own compiler: `make check-rocm HIPCLANG=/opt/rocm/lib/llvm/bin/clang++` (gate.sh does this with PARITY=1).

## Compiles today, all five targets

| What | Kernels | VGPR max | SGPR max | Scratch | Lowest occupancy (waves/SIMD) |
|---|---|---|---|---|---|
| compile_check.cu (P tier, every format) | 31 | 85 | 107 | none | 16 (gfx1100/1101), 10 (gfx1102, gfx12) |
| compile_check_w3.cu (Qwen4 window kernels) | 155 | 152 | 107 | none | 9 (gfx1100/1101), 6 (gfx1102, gfx12) |
| compile_check_t.cu (T tier, int8 WMMA) | 135 | 152 | 107 | none | 9 / 6 |
| sampler_compile.cu (device sampler) | 8 | 26 | 100 | none | 6 (LDS-bound: 38 KB in k_smp_select) |
| families/qwen4exp/q4x_engine.cu (whole step) | 199 | 152 | 107 | 3 kernels | 6 |

- The whole Qwen4 step also builds through CMake (`-DGGML_HIP=ON -DTIERLM_Q4X_ENGINE=ON`) into one static library with
  code objects for all five targets, and links against libamdhip64. Its host side compiles against the HIP runtime
  headers.
- Scratch is used only by cold, once-a-token kernels: k_ple and k_plecommit (208 B each) and k_embed (32 B). The likely
  cause is an array in a by-value parameter that is indexed at run time. The hot kernels have none.
- The Q4_K_M kernels on gfx1100: P tier 74-96 VGPRs (16 waves), T tier 88-111 (10-11 waves). On gfx1201 the same
  VGPR counts give 10-12 waves, because clang 18 models gfx12 (and gfx1102) with the smaller 1024-VGPR file. Check
  this with ROCm's compiler. The heaviest kernel is k_wgemv_epi<F32> at 152 VGPRs (6-9 waves).
- f32 denormals are kept in every kernel (`.amdhsa_float_denorm_mode_32 3`), as the GPU sampler needs. Builds are
  wave32: the build stops on a wave64 device pass, and tlm_check_wave checks the card at run time. There is no fast-math.

## Tensor-core (T) tier: the right WMMA on each architecture

The int8 tile (engine/gpu.h) is chosen at compile time. On gfx1100-1102 it uses `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`
(A/B in 4 VGPRs; lanes 16-31 repeat lanes 0-15). On gfx1200/1201 it uses `..._w32_gfx12` (A/B in 2 VGPRs; lanes 16-31
hold the second 8 of each 16 K). The assembly confirms both: 300 `v_wmma_i32_16x16x16_iu8` in compile_check_t and 212
in the step, with 4-register operands on gfx11 and 2-register operands on gfx12. P tier: `v_dot4_i32_iu8` (sudot4) on
all five targets.

**RDNA4 has, RDNA3 lacks:** FP8/BF8 WMMA (`v_wmma_f32_16x16x16_fp8_fp8` etc.), int4 WMMA at K=32 and sparse SWMMAC.
The engine uses none of them. F8_E4M3 weights are decoded in software on both generations, and nothing depends on
RDNA4-only instructions. FP8 WMMA is a later RDNA4-only speed-up: 8-bit context memory or FP8 weights could feed it
directly.

## Falls back or differs on AMD

- Programmatic dependent launch (sm_90+) is a no-op: plain launches inside hipGraph replays.
- cp.async and bulk copies (sm_80+/sm_90) become plain loads.
- Tier B (FP4 MMA, sm_120a) is NVIDIA-only.
- **Fixed (was: before measuring speed).** q4x_engine.cu queried the multiprocessor count only when the build
  isn't HIP (`#if !defined(TLM_HIP)` around the cudaDeviceGetAttribute block, about line 733). On AMD, `sms` stays at 8.
  That sizes k_router (8 blocks), k_qsa_score (16) and the capped grids (32) for an 8-CU card, while an RX 7800 XT has
  60 CUs and an RX 9070 XT 64. Move the MultiProcessorCount query out of that block (gpu.h maps it to
  hipDeviceAttributeMultiprocessorCount).
- On a card outside the five targets there is no code object, so kernels fail to launch. TIERLM_ENGINE=2 should check
  the card's gfx name when it starts (q4x owner) and fall back to the old engine.
- The Windows release zip (`package-windows.bat VERSION rocm`) builds ggml-hip.dll on its own, so it doesn't carry the
  new step. Use scripts\build-rocm-engine.bat (one tree) for AMD testing on Windows.
- The step's HIP calls return values that are ignored (`[[nodiscard]]` warnings in q4x_engine.cu, silenced with
  -Wno-unused-result). This is harmless, but errors there go unseen.

## Measure on a real card first (in this order)

1. `kernels_gpu_hip` / gate.sh PARITY=1 (kernels-gpu.txt). The int8 WMMA lane layouts for gfx11 and gfx12, the
   sudot4 signedness and the shuffle order have never run on AMD. Everything else rests on these.
2. The tiny-model family tests on ROCm0, then Y8 accuracy for the q4x candidates against the baseline (gate.py does
   both).
3. ROCm's own compiler (rocm-kernels.txt): VGPRs, scratch and occupancy, especially the gfx12 VGPR file and whether
   newer clang still spills in k_ple.
4. Y8 speed, baseline against TIERLM_ENGINE=2, after the `sms` fix. Qwen4-35B-A3B Q4_K_M (about 20 GB) doesn't fit a
   16 GB card, so the experts kept in RAM, not the kernels, may set the ceiling. Read the placement in the gate's
   results before tuning kernels.
5. hipGraph capture and instantiation of the step's graphs (hipGraphInstantiateWithFlags) on the latest ROCm, and the
   device sampler's results against the host sampler.
