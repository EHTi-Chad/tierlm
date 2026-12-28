# Standalone build of the GGUF reader and tools/gguf_diff (wave 2 line e, S10), for tests only.
# The integrator wires engine/core/gguf*.cpp into the main build. Its OS code is src/platform/file_map* (S9).
#
#   cmake -S engine/core -B build-core -G Ninja && cmake --build build-core -j2
#   options: -DTLM_SANITIZE=ON (ASan + UBSan)
cmake_minimum_required(VERSION 3.16)
project(tlm_core_gguf CXX C)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

option(TLM_SANITIZE "build with ASan and UBSan" OFF)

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


add_executable(gguf_corrupt_test tests/corrupt_test.cpp)
target_link_libraries(gguf_corrupt_test PRIVATE tlm_gguf)
