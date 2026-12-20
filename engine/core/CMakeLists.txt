# Standalone build of the ggml-free GGUF reader and tools/gguf_diff (wave 2 line e, S10), for tests only.
# The integrator wires engine/core/gguf*.cpp into the main build. Its OS code is src/platform/file_map* (S9).
#
#   cmake -S engine/core -B build-core -G Ninja && cmake --build build-core -j2
#   options: -DTLM_SANITIZE=ON (ASan + UBSan)   -DTLM_GGML_DIR=<ggml fork checkout> (gguf_diff --ggml)
cmake_minimum_required(VERSION 3.16)
project(tlm_core_gguf CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(TLM_SANITIZE "build with ASan and UBSan" OFF)
set(TLM_GGML_DIR "" CACHE PATH "ggml fork checkout: builds gguf_diff --ggml")

get_filename_component(TLM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(TLM_CONTRACTS "${TLM_ROOT}/engine/include")

if(MSVC)
  add_compile_options(/W4)
else()
  add_compile_options(-Wall -Wextra)
endif()
if(TLM_SANITIZE AND NOT MSVC)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(tlm_gguf STATIC gguf.cpp gguf_types.cpp
            "${TLM_ROOT}/src/platform/file_map_posix.cpp" "${TLM_ROOT}/src/platform/file_map_win.cpp")
target_include_directories(tlm_gguf PUBLIC "${TLM_CONTRACTS}" "${TLM_ROOT}/src" "${TLM_ROOT}/engine")

add_executable(gguf_diff "${TLM_ROOT}/tools/gguf_diff.cpp")
target_link_libraries(gguf_diff PRIVATE tlm_gguf)

add_executable(gguf_api_test tests/api_test.cpp)
target_link_libraries(gguf_api_test PRIVATE tlm_gguf)

if(TLM_GGML_DIR)
  # Only ggml's CPU-free base (ggml.c, gguf.cpp and what they call): enough to read GGUF headers.
  file(GLOB TLM_GGML_BASE
    "${TLM_GGML_DIR}/src/ggml.c" "${TLM_GGML_DIR}/src/ggml.cpp" "${TLM_GGML_DIR}/src/gguf.cpp"
    "${TLM_GGML_DIR}/src/ggml-quants.c" "${TLM_GGML_DIR}/src/ggml-threading.cpp")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/ggml_ref/ggml-version.h"
       "#pragma once\n#define GGML_VERSION \"ref\"\n#define GGML_COMMIT \"ref\"\n")
  add_library(tlm_ggml_ref STATIC ${TLM_GGML_BASE} tests/ggml_ref_stubs.c)
  target_include_directories(tlm_ggml_ref PUBLIC "${TLM_GGML_DIR}/include"
                             PRIVATE "${TLM_GGML_DIR}/src" "${CMAKE_CURRENT_BINARY_DIR}/ggml_ref")
  target_compile_options(tlm_ggml_ref PRIVATE -w)
  add_executable(gguf_diff_ggml "${TLM_ROOT}/tools/gguf_diff.cpp")
  target_compile_definitions(gguf_diff_ggml PRIVATE TLM_GGUF_DIFF_GGML)
  target_link_libraries(gguf_diff_ggml PRIVATE tlm_gguf tlm_ggml_ref m)
endif()

add_executable(gguf_corrupt_test tests/corrupt_test.cpp)
target_link_libraries(gguf_corrupt_test PRIVATE tlm_gguf)
