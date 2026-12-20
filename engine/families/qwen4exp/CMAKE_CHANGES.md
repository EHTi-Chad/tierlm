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

## 4. Windows from tierlm itself: window_hook.patch (src/model/engine.inc, src/model/step.cpp, src/model_engine.cpp)

`git apply engine/families/qwen4exp/window_hook.patch` (applies to w3-h at db4eb1e; checked to compile with and without
TIERLM_Q4X_ENGINE). With TIERLM_ENGINE=2 the engine also takes windows of 2-16 tokens (one conversation, cells = positions,
no images, no hidden state wanted): undoable checks (snapshots > 1) and plain windows. `Model::accept` hands an engine
check's n_keep to the engine (which advances its own DeltaNet / n-gram state) and cuts the KV rows as today.
Everything else, and every build without the engine, is unchanged (tlm_window_ stays null).
Limit that matters for Y1: DFlash and MTP ask for hidden states (`want_hidden`), so their checks still run ggml's graph;
the engine needs the drafter taps as outputs next (the trace hook is the place: a point list of tapped layers).
