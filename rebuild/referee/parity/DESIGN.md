# Kernel parity: how every engine kernel is checked before its speed counts

PLAN rule 7: a kernel must match its reference before its speed counts. This folder is where that is enforced for
the ggml-free engine (`engine/`). It runs today on the CPU; the GPU half is written but has not been built.

## The three levels

| Level | What is compared | Reference | Where it runs |
|---|---|---|---|
| P0 decode | every number of every block a kernel reads | gguf-py's decoders (llama.cpp's Python: the formats' definitions, independent of tierlm) | CPU (`parity_cpu`) |
| P1 kernel | each GPU kernel's output on fixed inputs | a plain double-precision CPU loop over P0's numbers | CPU emulation (`TLM_HOST_EMU`) and the GPU (`parity_gpu`) |
| P2 model | a layer, then the whole step | the current path's per-layer trace and logits (the gate's accuracy check) | the gate (`gate/accuracy.py`) |

P0 is the floor: if decoding is wrong, nothing above it can be right. P1 says one kernel is right on its own. P2
catches what only shows in combination (layouts, strides, graph capture, the wrong weights fed to a right kernel).

## Formats and tolerances

Inputs: 16 rows x 2048 numbers per format, random bits with every half-precision scale finite (5% zeros and 5%
subnormals mixed in, since those take a different decoding path), seeded so the files never change.

| Check | Formats | Tolerance | Why that number |
|---|---|---|---|
| decode | all: Q4_0/1, Q5_0/1, Q8_0, Q2_K..Q6_K, IQ4_NL, IQ4_XS, MXFP4, NVFP4, F16, BF16, F32, F8_E4M3 (and every i-quant once it exists) | 1e-6 of the row's largest value (measured: 0, bit for bit, on all 18) | decoding is a few exact float operations; anything above one rounding is a bug |
| dot, 8-bit activation | block formats | 1e-5 of the sum of \|products\| (measured: 1e-8 to 4e-8) | integer dot products are exact; only the float sums of 128 half-units round |
| dot vs full activation | block formats | reported, not gated (measured 2e-4 to 2e-3) | the activation's own 8-bit rounding; the model-level check judges whether it matters |
| GPU vs reference | same as above | same | the GPU runs the same source; only summation order differs |
| BF16 / F16 products (P1, to write) | F16, BF16 weights | 1e-6 x sqrt(K) of the sum of \|products\| with f32 accumulation | f32 accumulation over K terms |
| fused kernels (P1, to write): rms_norm + mix, router + top-k, SwiGLU experts, DeltaNet step, attention | per kernel | relative L2 error 1e-5 (f32 inside), 2e-3 (f16/bf16 inside); top-k: identical set unless the k-th and (k+1)-th scores are within 1e-6 | rounding of the stated precision; a wrong expert pick is a real error |
| tensor-core kernels (tier T, B) | each format they read | the same tolerance as the tier P kernel of that format, against the same reference | tier P is the parity baseline (PLAN architecture 3) |
| NVFP4/FP8 native (tier B) | NVFP4, FP8 | relative L2 2e-3 against the reference product, plus the gate's model check | the hardware rounds the activation to FP4/FP8 itself |

## Target layout (CMake)

```
engine/
  CMakeLists.txt            add_subdirectory(tests/parity) once engine/ has its own project
  core/  repack/  families/                 (OS calls: src/platform/ only)
  kernels/
    backend/                cuda.h, hip.h (today: engine/gpu.h)
    p/  t/  b/              tiers: portable, tensor-core, Blackwell
  tests/parity/             this folder, moved
    (fixtures: engine/kernels/tests/gen_fixtures.py, the one generator; needs gguf + numpy)
    parity_common.h         loading, activations, the reference dot
    parity_cpu.cpp          P0 + P1 under TLM_HOST_EMU          target parity_cpu   (every build)
    parity_gpu.cu           P0 + P1 on the GPU                  target parity_gpu   (TLM_PARITY_CUDA / TLM_PARITY_HIP)
    k_<kernel>.cu           one file per new kernel, same shape  targets parity_<kernel>
```

Every target is a `ctest` test that takes the fixture folder and ends with `PARITY PASS` or `PARITY FAIL`; the gate
reads that last line. CUDA and HIP compile the same `.cu` (HIP: `LANGUAGE HIP`, `TLM_HIP`), so one test covers
NVIDIA and AMD; the AMD run happens on the AMD tester's PC (Y8).

## Adding a kernel (the rule for the kernel agents)

1. Write its CPU reference in `parity_common.h` style: plain loops, doubles, reading numbers through P0's decoding.
2. Write `k_<kernel>.cu`: fixed seeded inputs (shapes from the real model: Qwen4-35B-A3B's are in tools/kbench.cpp),
   run the kernel, compare with the stated tolerance, print one line per case and `PARITY PASS/FAIL` last.
3. If the kernel's code can be built as plain C++ (`TLM_HOST_EMU`, as wdot.cuh is), add that to `parity_cpu` too:
   then it is checked on every machine, including ones without a GPU.
4. Only then time it (tools/kbench.cpp's way: many copies of the weights so the L2 cache doesn't hold them) and put
   it behind a switch the gate can turn on as a candidate.

## What ran here (Dec 19, CPU, g++ 13, -O2)

```
18 formats pass, 0 fail, 9 in the fixtures but not in engine/quant.h:
IQ2_XXS, IQ2_XS, IQ3_XXS, IQ1_S, IQ3_S, IQ2_S, IQ1_M, TQ1_0, TQ2_0
PARITY PASS
```
All 18 formats decode bit for bit like gguf-py; the dot products are within 4e-8. Three deliberate bugs put into a
copy of the headers (a Q4_K scale bit, the NVFP4 group scale, the Q6_K offset) were each caught (FAIL, errors 2e-3 to
0.15). `parity_gpu.cu` has not been compiled: no CUDA toolkit here.

The missing i-quants matter: Unsloth's low-bit UD files (UD-IQ3_XXS, UD-IQ2_XXS, ...) use IQ2/IQ3 tensors, so
those formats are needed before ggml can be removed (PLAN rule 1: GGUF files as they come).
