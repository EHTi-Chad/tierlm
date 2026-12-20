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

## 4. Not CMake, but needed for windows from tierlm itself (step.cpp / model.h are lines g's and a's)

The engine takes windows of 2-16 tokens with undo (`Engine::step(n, pos0, ..., undo=true)` then `accept(n_keep)`), but
today's `Model::step` sends only `n_tok == 1` to `engine_step`, and `Model::accept` knows only ggml's pending graph. To
measure checks on the yardsticks (the budget's biggest lever) the hook needs, behind `TIERLM_ENGINE=2`:
- step.cpp: `if (tlm_on_ && (n_tok == 1 || engine_v2_window_ok))` where the window case is one conversation, cells equal
  to positions, no images, `snapshots >= n_tok` or 0, `n_logits` 1 or n_tok, no hidden state wanted (MTP / DFlash taps
  come later from `TraceDst`-style outputs);
- model.h: a member to remember that the engine ran the last undoable step, and `Model::accept(n_keep)` calling the
  engine's `accept(n_keep)` (then `n_past_ -= d; free_cells_from(0, n_past_)` as today) instead of the ggml rollback;
- model_engine.cpp then needs an `engine_window(...)` beside `engine_step` (the embedding and n-gram rows for n tokens,
  the QSA host keys for n tokens). Line h can write it once the two members exist.
