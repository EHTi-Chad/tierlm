# CMake lines the gpt-oss family needs (for the integrator)

This folder doesn't edit CMakeLists.txt or src/. These are the lines to add. Everything is off unless asked for, so
default builds don't change. The blocks follow the TIERLM_Q4X_ENGINE / TIERLM_Q35_ENGINE blocks; only the target name,
the files and the define differ.

## 1. The library and TIERLM_ENGINE=2 (CUDA or ROCm builds only)

```cmake
# The gpt-oss family's step (engine/families/gptoss): gpt-oss-20b / 120b / HyperNova-60B on the kernel library's shared
# blocks, ggml-free, one source for CUDA and HIP. With it, TIERLM_ENGINE=2 at run time sends gpt-oss reply steps, guess
# checks and short windows to the new step (src/model_engine.cpp after engine/families/gptoss/gpo_hook.patch);
# TIERLM_ENGINE unset, 0 or 1 is unchanged.
option(TIERLM_GPO_ENGINE "Build the new ggml-free gpt-oss step (TIERLM_ENGINE=2 at run time)" OFF)
if(TIERLM_GPO_ENGINE AND TIERLM_CUDA)
  enable_language(CUDA)
  add_library(tlm_gptoss STATIC engine/families/gptoss/gpo_engine.cu engine/families/gptoss/family.cpp)
  target_include_directories(tlm_gptoss PUBLIC engine engine/include)
  target_compile_features(tlm_gptoss PUBLIC cxx_std_17)
  if(CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES "native|all")
    set_property(TARGET tlm_gptoss PROPERTY CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES})
  else()
    set_property(TARGET tlm_gptoss PROPERTY CUDA_ARCHITECTURES 75 86 89 120)
  endif()
  target_compile_options(tlm_gptoss PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
  if(GGML_STATIC)
    set_property(TARGET tlm_gptoss PROPERTY CUDA_RUNTIME_LIBRARY Static)
  else()
    set_property(TARGET tlm_gptoss PROPERTY CUDA_RUNTIME_LIBRARY Shared)
  endif()
  target_link_libraries(tierlm_core PRIVATE tlm_gptoss)
  target_compile_definitions(tierlm_core PRIVATE TIERLM_GPO_ENGINE=1)
  target_include_directories(tierlm_core PRIVATE engine)
elseif(TIERLM_GPO_ENGINE AND GGML_HIP)
  # (CMAKE_HIP_ARCHITECTURES / enable_language(HIP) / find_package(hip) as in the TIERLM_Q4X_ENGINE HIP block: share them)
  add_library(tlm_gptoss STATIC engine/families/gptoss/gpo_engine.cu engine/families/gptoss/family.cpp)
  set_source_files_properties(engine/families/gptoss/gpo_engine.cu PROPERTIES LANGUAGE HIP)
  target_include_directories(tlm_gptoss PUBLIC engine engine/include)
  target_compile_features(tlm_gptoss PUBLIC cxx_std_17)
  set_property(TARGET tlm_gptoss PROPERTY HIP_ARCHITECTURES gfx1100 gfx1101 gfx1102 gfx1200 gfx1201)
  set_property(TARGET tlm_gptoss PROPERTY HIP_STANDARD 17)
  target_compile_definitions(tlm_gptoss PRIVATE TLM_HIP=1)
  target_compile_options(tlm_gptoss PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -mno-wavefrontsize64 -fno-gpu-flush-denormals-to-zero -fno-fast-math -Wno-unused-result>)
  target_link_libraries(tlm_gptoss PUBLIC hip::host)
  target_link_libraries(tierlm_core PRIVATE tlm_gptoss)
  target_compile_definitions(tierlm_core PRIVATE TIERLM_GPO_ENGINE=1)
  target_include_directories(tierlm_core PRIVATE engine)
elseif(TIERLM_GPO_ENGINE)
  message(STATUS "TIERLM_GPO_ENGINE: needs a CUDA (TIERLM_CUDA) or ROCm (GGML_HIP) build; left out")
endif()
```

Notes:
- family.cpp needs engine/core/registry.cpp and tensor_table.cpp (tlm_engine has them) only when the family is used
  through the registry (section 2). The TIERLM_ENGINE=2 path uses only gpo_engine.cu. If tierlm_core links without
  tlm_engine, drop family.cpp from this library or add those two core files.
- `gpo_kernels.cuh` defines non-template `__global__` functions: include it from one translation unit only
  (gpo_engine.cu does).
- No `--use_fast_math`: the parity tests assume expf / cosf / sinf as compiled by default.
- Build cost: one translation unit, about 10 weight types x 3 templated kernels plus 3 x 2 attention instances. In host
  emulation (g++ -O2) it compiles in about 75 s on this box.

## 2. The family through the registry (TIERLM_NEW_ENGINE builds)

`target_link_libraries(tlm_engine PUBLIC tlm_gptoss)`, with the object linked whole
(`$<LINK_LIBRARY:WHOLE_ARCHIVE,tlm_gptoss>` on CMake 3.24+, or refer to `tlm::gpo::gptoss_family_linked`). Then
`make_family("gpt-oss")` finds it.

## 3. src/model_engine.cpp

Apply `engine/families/gptoss/gpo_hook.patch` (`git apply engine/families/gptoss/gpo_hook.patch` from the repository
root, against this branch's src/model_engine.cpp). It touches only that file. With the qwen35 hook
(engine/families/qwen35/q35_hook.patch) also applied, the two patches touch the same five places
(includes, the anonymous namespace's end, `engine_make`'s start, `engine_takes_windows`, `engine_step`, the hidden-row
pointer in `engine_window`); apply one, then the other by hand: each adds its own `#if defined(...)` block and they don't
interact (each branch runs only for its own architectures). README.md, "Routing TIERLM_ENGINE=2", explains the pieces.

## 4. Tests (optional, no GPU)

`make -C engine/families/gptoss test` (the emulator parity, see README.md). For the referee, a ctest entry could run it
when python3 with numpy and gguf is found. It takes about 15 minutes of one core.
