# CMake lines the qwen35 family needs (for the integrator)

This folder doesn't edit CMakeLists.txt or src/. These are the lines to add. Everything is off unless asked for, so
default builds don't change. The blocks copy the TIERLM_Q4X_ENGINE blocks (CMakeLists.txt lines 85-140). Only the target
name, the files and the define differ.

## 1. The library and TIERLM_ENGINE=2 (CUDA or ROCm builds only)

Put this after the TIERLM_Q4X_ENGINE block:

```cmake
# The qwen35 family's step (engine/families/qwen35, phase 8): Qwen3.5 / 3.6 / 3.8 dense and MoE and Qwen3-Next on the
# kernel library's shared blocks, ggml-free, one source for CUDA and HIP. With it, TIERLM_ENGINE=2 at run time sends
# those models' reply steps, guess checks and short windows to the new step (src/model_engine.cpp after
# engine/families/qwen35/q35_hook.patch); TIERLM_ENGINE unset, 0 or 1 is unchanged.
option(TIERLM_Q35_ENGINE "Build the new ggml-free Qwen3.5 / Qwen3-Next step (TIERLM_ENGINE=2 at run time)" OFF)
if(TIERLM_Q35_ENGINE AND TIERLM_CUDA)
  enable_language(CUDA)
  add_library(tlm_qwen35 STATIC engine/families/qwen35/q35_engine.cu engine/families/qwen35/family.cpp)
  target_include_directories(tlm_qwen35 PUBLIC engine engine/include)
  target_compile_features(tlm_qwen35 PUBLIC cxx_std_17)
  if(CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES "native|all")
    set_property(TARGET tlm_qwen35 PROPERTY CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES})
  else()
    set_property(TARGET tlm_qwen35 PROPERTY CUDA_ARCHITECTURES 75 86 89 120)
  endif()
  target_compile_options(tlm_qwen35 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
  if(GGML_STATIC)
    set_property(TARGET tlm_qwen35 PROPERTY CUDA_RUNTIME_LIBRARY Static)
  else()
    set_property(TARGET tlm_qwen35 PROPERTY CUDA_RUNTIME_LIBRARY Shared)
  endif()
  target_link_libraries(tierlm_core PRIVATE tlm_qwen35)
  target_compile_definitions(tierlm_core PRIVATE TIERLM_Q35_ENGINE=1)
  target_include_directories(tierlm_core PRIVATE engine)
elseif(TIERLM_Q35_ENGINE AND GGML_HIP)
  # (CMAKE_HIP_ARCHITECTURES / enable_language(HIP) / find_package(hip) as in the TIERLM_Q4X_ENGINE HIP block: share them
  # if both are on)
  add_library(tlm_qwen35 STATIC engine/families/qwen35/q35_engine.cu engine/families/qwen35/family.cpp)
  set_source_files_properties(engine/families/qwen35/q35_engine.cu PROPERTIES LANGUAGE HIP)
  target_include_directories(tlm_qwen35 PUBLIC engine engine/include)
  target_compile_features(tlm_qwen35 PUBLIC cxx_std_17)
  set_property(TARGET tlm_qwen35 PROPERTY HIP_ARCHITECTURES gfx1100 gfx1101 gfx1102 gfx1200 gfx1201)
  set_property(TARGET tlm_qwen35 PROPERTY HIP_STANDARD 17)
  target_compile_definitions(tlm_qwen35 PRIVATE TLM_HIP=1)
  target_compile_options(tlm_qwen35 PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -mno-wavefrontsize64 -fno-gpu-flush-denormals-to-zero -fno-fast-math -Wno-unused-result>)
  target_link_libraries(tlm_qwen35 PUBLIC hip::host)
  target_link_libraries(tierlm_core PRIVATE tlm_qwen35)
  target_compile_definitions(tierlm_core PRIVATE TIERLM_Q35_ENGINE=1)
  target_include_directories(tierlm_core PRIVATE engine)
elseif(TIERLM_Q35_ENGINE)
  message(STATUS "TIERLM_Q35_ENGINE: needs a CUDA (TIERLM_CUDA) or ROCm (GGML_HIP) build; left out")
endif()
```

Notes:
- family.cpp needs engine/core/registry.cpp and tensor_table.cpp (tlm_engine has them) only when the family is used
  through the registry (section 2). The TIERLM_ENGINE=2 path uses only q35_engine.cu. If tierlm_core links without
  tlm_engine, either drop family.cpp from this library or add those two core files.
- `q35_kernels.cuh` defines non-template `__global__` functions. Include it from one translation unit only (q35_engine.cu
  does).
- No `--use_fast_math`. The parity tests assume expf/rsqrtf as compiled by default.
- Build cost: one translation unit. In host emulation (g++) it compiles in about 30 s on this box.
- With both TIERLM_Q4X_ENGINE and TIERLM_Q35_ENGINE on, each family takes its own architectures. The patch keeps the
  qwen4exp path as it is.

## 2. The family through the registry (TIERLM_NEW_ENGINE builds)

`target_link_libraries(tlm_engine PUBLIC tlm_qwen35)`, with the object linked whole
(`$<LINK_LIBRARY:WHOLE_ARCHIVE,tlm_qwen35>` on CMake 3.24+, or refer to `tlm::q35::qwen35_family_linked`). Then
`make_family("qwen35")`, `make_family("qwen35moe")` and `make_family("qwen3next")` find it.

## 3. src/model_engine.cpp

Apply `engine/families/qwen35/q35_hook.patch` (`git apply engine/families/qwen35/q35_hook.patch` from the repository
root). It touches only src/model_engine.cpp. README.md, "Routing TIERLM_ENGINE=2", explains it piece by piece.

## 4. Tests (optional, no GPU)

`make -C engine/families/qwen35 test` (the emulator parity, see README.md). For the referee, a ctest entry could run it
when python3 with numpy and gguf is found.
