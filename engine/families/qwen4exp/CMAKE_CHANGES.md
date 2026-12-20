# CMake lines the qwen4exp family needs (for the integrator, line g)

Line h doesn't edit CMakeLists.txt. These are the lines to add; everything here is off unless a GPU build asks for it,
so default builds don't change (checked: tiny tests byte-identical, see README.md).

## 1. The library (CUDA or ROCm builds only)

```cmake
# engine/families/qwen4exp: the ggml-free qwen4exp decode step (compartment 4). q4x_engine.cu is one source for CUDA
# and HIP; family.cpp is plain C++ (tlm::Family "qwen4exp", registered by a static object: link it whole).
if(TIERLM_CUDA OR TIERLM_HIP)
  add_library(tlm_qwen4exp STATIC engine/families/qwen4exp/q4x_engine.cu engine/families/qwen4exp/family.cpp)
  target_include_directories(tlm_qwen4exp PUBLIC engine engine/include)
  target_compile_features(tlm_qwen4exp PUBLIC cxx_std_17)
  if(TIERLM_HIP)
    set_source_files_properties(engine/families/qwen4exp/q4x_engine.cu PROPERTIES LANGUAGE HIP)
    set_property(TARGET tlm_qwen4exp PROPERTY HIP_ARCHITECTURES gfx1100 gfx1101 gfx1102 gfx1200 gfx1201)
  else()
    set_property(TARGET tlm_qwen4exp PROPERTY CUDA_ARCHITECTURES 75 86 89 120)
    target_compile_options(tlm_qwen4exp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
  endif()
  # family.cpp needs engine/core/registry.cpp and tensor_table.cpp (tlm_engine has them) when the family is used
  # through the registry; the TIERLM_ENGINE=2 path below needs only q4x_engine.cu.
endif()
```

Notes:
- `engine/core/gguf.cpp` etc. are not needed by the library (the family reads metadata through `tlm::ModelInfo`).
- The kernels' non-template `__global__` functions are defined in `q4x_kernels.cuh`: include it from one translation
  unit only (q4x_engine.cu does).
- No `--use_fast_math`: expf/rsqrtf as compiled by default were what the token engine was measured with.
- sm_120a (FP4 MMA, tier B) isn't used yet.

## 2. TIERLM_ENGINE=2 in today's tierlm (src/model_engine.cpp)

```cmake
if(TARGET tlm_qwen4exp)
  target_link_libraries(tierlm_core PRIVATE tlm_qwen4exp)
  target_compile_definitions(tierlm_core PRIVATE TIERLM_Q4X_ENGINE=1)
  target_include_directories(tierlm_core PRIVATE engine)          # "families/qwen4exp/q4x.h"
endif()
```

With it, `TIERLM_ENGINE=2` makes the reply steps the token engine took run on the new step; `TIERLM_ENGINE` unset, 0
or 1 is unchanged, and so is a build without these lines (TIERLM_ENGINE=2 then runs the token engine).

## 3. The family through the registry (TIERLM_NEW_ENGINE builds)

`target_link_libraries(tlm_engine PUBLIC tlm_qwen4exp)` with the object linked whole
(`$<LINK_LIBRARY:WHOLE_ARCHIVE,tlm_qwen4exp>` on CMake 3.24+, or refer to `tlm::q4x::qwen4exp_family_linked`), so
`make_family("qwen4exp")` finds it. Until the core (Backend, ContextPool, GraphCache) exists, step.cpp only reports it.

## 4. Windows from tierlm itself: applied (Dec 20)

window_hook.patch is now in the tree (src/model/engine.inc, step.cpp, model_engine.cpp), extended: steps that want
hidden states go to the engine too, and the engine is made by the first window if no plain step came first. Builds
without TIERLM_Q4X_ENGINE are unchanged (tiny tests byte-identical with /tmp/rb-build). For the referee's candidates
(rebuild/referee/candidates.txt, "q4x" lines) the GPU build needs sections 1-2 above.

## 5. Shared files this line edited (Dec 20, evening), for the owners to review

- src/model/mtp.cpp: three lines at the top of mtp_eval asking the engine first (Model::engine_mtp).
- src/model.h: engine_check_able / engine_check_arm / engine_check_take (the device accept, see model_engine.cpp).
- src/speculate.h / speculate.cpp: set_device_accept and the arm / take around the check's eval_ex (host accept unchanged
  as the fallback). All of it is inert unless TIERLM_ENGINE=2 in a TIERLM_Q4X_ENGINE build.
- (Dec 21) src/model_dflash.cpp: one line each at the top of dflash_context, dflash_guess and dflash_forget asking the
  engine first (Model::engine_dflash_*, model_engine.cpp); src/model/engine.inc: their handles. Inert as above.
- (Dec 21, later) CMakeLists.txt: after the Q4X block (not its HIP lines), `tlm_q4x_cpu` (engine/cpu: cpu.cpp, worker.cpp,
  the kern_* levels with their flags, C++20) linked into tierlm_core when tlm_qwen4exp exists: the RAM experts' worker.
  Not configured here (no CUDA/HIP toolchain on this box); the same sources build with engine/cpu's Makefile.
- (Dec 21, later) src/model/step.cpp: the engine hook also takes prompts of 17+ tokens when engine_takes_prompts()
  (TIERLM_Q4X_PREFILL=1); src/model/engine.inc: the prompt handles, engine_ramx_sync, engine_takes_prompts.
- (Dec 21) tests/dflash_ref.py: `--a8` (every product's input rounded to 8-bit blocks first, as the engine and ggml with
  Q8_0 weights compute); without it the script is unchanged.
