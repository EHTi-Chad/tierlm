# Kernel parity tests for the ggml-free engine (engine/). Standalone for now; when engine/ gets its own CMake
# project, add_subdirectory() this folder from there (README "Kernel parity", "Target layout").
#   CPU only (any machine):  cmake -S . -B build && cmake --build build && ctest --test-dir build
#   NVIDIA:  -DTLM_PARITY_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120      AMD:  -DTLM_PARITY_HIP=ON -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake_minimum_required(VERSION 3.24)
project(tlm_parity LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(TLM_ENGINE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../../engine" CACHE PATH "the engine/ folder")
option(TLM_PARITY_CUDA "also build the GPU parity test for NVIDIA (CUDA)" OFF)
option(TLM_PARITY_HIP "also build the GPU parity test for AMD (ROCm/HIP)" OFF)

# The fixtures (gguf-py's decoding of random blocks of every format, all finite): written by line c's generator,
# engine/kernels/tests/gen_fixtures.py (the one generator; the referee's own copy is gone), needs gguf and numpy
find_package(Python3 COMPONENTS Interpreter)
set(TLM_FIXTURES "${CMAKE_BINARY_DIR}/fixtures" CACHE PATH "where the fixtures are written")
set(TLM_FIXTURE_GEN "${TLM_ENGINE_DIR}/kernels/tests/gen_fixtures.py")
if(Python3_FOUND)
  add_custom_command(OUTPUT "${TLM_FIXTURES}/manifest.txt"
                     COMMAND Python3::Interpreter -I "${TLM_FIXTURE_GEN}" "${TLM_FIXTURES}"
                     DEPENDS "${TLM_FIXTURE_GEN}" COMMENT "parity fixtures (gguf-py, engine/kernels/tests/gen_fixtures.py)")
  add_custom_target(parity_fixtures DEPENDS "${TLM_FIXTURES}/manifest.txt")
endif()

function(tlm_warnings t)
  if(MSVC)
    target_compile_options(${t} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W3;/wd4068;/utf-8>")
  else()
    target_compile_options(${t} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wno-unknown-pragmas>")
  endif()
endfunction()

enable_testing()

# P0: the engine's decoding and dot products, built as plain C++ (TLM_HOST_EMU), against the fixtures
add_executable(parity_cpu parity_cpu.cpp)
target_include_directories(parity_cpu PRIVATE "${TLM_ENGINE_DIR}")
tlm_warnings(parity_cpu)
add_test(NAME parity_cpu COMMAND parity_cpu "${TLM_FIXTURES}")

# P1: the same on the GPU
if(TLM_PARITY_CUDA)
  enable_language(CUDA)
  add_executable(parity_gpu parity_gpu.cu)
  target_include_directories(parity_gpu PRIVATE "${TLM_ENGINE_DIR}")
  target_compile_definitions(parity_gpu PRIVATE TLM_CUDA)
  if(MSVC)
    target_compile_options(parity_gpu PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
  endif()
  add_test(NAME parity_gpu COMMAND parity_gpu "${TLM_FIXTURES}")
elseif(TLM_PARITY_HIP)
  enable_language(HIP)
  add_executable(parity_gpu parity_gpu.cu)
  set_source_files_properties(parity_gpu.cu PROPERTIES LANGUAGE HIP)
  target_include_directories(parity_gpu PRIVATE "${TLM_ENGINE_DIR}")
  target_compile_definitions(parity_gpu PRIVATE TLM_HIP)
  add_test(NAME parity_gpu COMMAND parity_gpu "${TLM_FIXTURES}")
endif()
