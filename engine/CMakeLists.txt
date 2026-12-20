# tlm_engine: the ggml-free engine's host code as one static library (wave 3, line g). Added by the main
# CMakeLists.txt only with -DTIERLM_NEW_ENGINE=ON (default OFF: the build is then exactly as before).
#
#   engine/include/tlm/*.h   the contracts            #include "tlm/core.h"
#   engine/*.h               quant.h, gpu.h ...       #include "quant.h"
#   engine/core              GGUF reader, family registry, TensorTable adapter   #include "core/registry.h"
#   engine/cpu               CPU kernels (AVX2 / AVX-512 picked at run time)     #include "cpu/cpu.h"
#   engine/kernels           device code (headers; its host tests are registered below)
#
# No ggml anywhere in this target. ggml appears only as a test oracle in engine/core's own standalone build
# (TLM_GGML_DIR), never here. The folders' own CMake/Make files stay for standalone work.
find_package(Threads REQUIRED)

add_library(tlm_engine STATIC
  core/gguf.cpp core/gguf_types.cpp core/registry.cpp core/tensor_table.cpp
  ../src/platform/file_map_posix.cpp ../src/platform/file_map_win.cpp   # (OS code: src/platform only, S9)
  cpu/cpu.cpp cpu/kern_scalar.cpp)
# Public: the contracts and engine/ itself. Never engine/core: its gguf.h would shadow ggml's gguf.h in src/.
target_include_directories(tlm_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
# src/ for "platform/file_map.h" (engine/core/gguf.h maps files through it)
target_include_directories(tlm_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../src)
target_link_libraries(tlm_engine PUBLIC Threads::Threads)
# engine/cpu uses C++20 (std::atomic wait/notify); the public headers stay C++17 for src/.
set_target_properties(tlm_engine PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
if(MSVC)
  target_compile_options(tlm_engine PRIVATE /W4)
else()
  target_compile_options(tlm_engine PRIVATE -Wall -Wextra)
endif()

# CPU kernel levels: each file gets its own instruction-set flags; nothing else is built with them (engine/cpu/kern.inc).
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  target_sources(tlm_engine PRIVATE cpu/kern_avx2.cpp cpu/kern_avx2vnni.cpp cpu/kern_avx512.cpp cpu/kern_avx512vnni.cpp)
  set_source_files_properties(cpu/cpu.cpp cpu/kern_avx2.cpp cpu/kern_avx2vnni.cpp cpu/kern_avx512.cpp cpu/kern_avx512vnni.cpp
                              PROPERTIES COMPILE_DEFINITIONS TLM_CPU_X86=1)
  if(MSVC)
    set_source_files_properties(cpu/kern_avx2.cpp cpu/kern_avx2vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(cpu/kern_avx512.cpp cpu/kern_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set(TLM_A2 -mavx2 -mfma -mf16c)
    set(TLM_A5 ${TLM_A2} -mavx512f -mavx512bw -mavx512vl -mavx512dq)
    set_source_files_properties(cpu/kern_avx2.cpp PROPERTIES COMPILE_OPTIONS "${TLM_A2}")
    set_source_files_properties(cpu/kern_avx2vnni.cpp PROPERTIES COMPILE_OPTIONS "${TLM_A2};-mavxvnni")
    set_source_files_properties(cpu/kern_avx512.cpp PROPERTIES COMPILE_OPTIONS "${TLM_A5}")
    set_source_files_properties(cpu/kern_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "${TLM_A5};-mavx512vnni")
  endif()
endif()

# ---- tests (ctest), the folders' existing ones plus N0's ----
option(TIERLM_NEW_ENGINE_TESTS "Build and register the new engine's tests" ON)
if(NOT TIERLM_NEW_ENGINE_TESTS)
  return()
endif()

add_executable(tlm_contract_smoke include/tests/contract_smoke.cpp)
target_link_libraries(tlm_contract_smoke PRIVATE tlm_engine)
target_compile_options(tlm_contract_smoke PRIVATE $<IF:$<CXX_COMPILER_ID:MSVC>,/UNDEBUG,-UNDEBUG>)   # it checks with assert()
add_test(NAME tlm_contract_smoke COMMAND tlm_contract_smoke)
if(NOT WIN32)
  add_test(NAME tlm_contract_headers COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/include/check.sh)
endif()

add_executable(tlm_n0_test core/tests/n0_test.cpp)
target_include_directories(tlm_n0_test PRIVATE core)
target_link_libraries(tlm_n0_test PRIVATE tlm_engine)
add_test(NAME tlm_n0 COMMAND tlm_n0_test)
set_tests_properties(tlm_n0 PROPERTIES PASS_REGULAR_EXPRESSION "N0 PASS")

add_executable(tlm_cpu_parity cpu/tests/parity.cpp)
target_link_libraries(tlm_cpu_parity PRIVATE tlm_engine)
set_target_properties(tlm_cpu_parity PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
add_test(NAME tlm_cpu_parity COMMAND tlm_cpu_parity 2)
set_tests_properties(tlm_cpu_parity PROPERTIES PASS_REGULAR_EXPRESSION "PARITY PASS")

add_executable(tlm_gguf_diff ${PROJECT_SOURCE_DIR}/tools/gguf_diff.cpp)
target_link_libraries(tlm_gguf_diff PRIVATE tlm_engine)
add_executable(tlm_gguf_api_test core/tests/api_test.cpp)
target_link_libraries(tlm_gguf_api_test PRIVATE tlm_engine)
add_executable(tlm_gguf_corrupt_test core/tests/corrupt_test.cpp)
target_link_libraries(tlm_gguf_corrupt_test PRIVATE tlm_engine)

foreach(t parity_types wgemv_emu)
  add_executable(tlm_kernels_${t} kernels/tests/${t}.cpp)
  target_compile_options(tlm_kernels_${t} PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas>)
endforeach()

# Tests that need generated files: Python with gguf (gguf-py 0.19+) and numpy.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  set(TLM_TEST_WORK ${CMAKE_CURRENT_BINARY_DIR}/test-files)
  add_test(NAME tlm_files_setup COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/core/tests/make_edge_cases.py ${TLM_TEST_WORK}/edge)
  add_test(NAME tlm_fixtures_setup COMMAND
           ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/kernels/tests/gen_fixtures.py ${TLM_TEST_WORK}/fixtures)
  set_tests_properties(tlm_files_setup PROPERTIES FIXTURES_SETUP tlm_edge)
  set_tests_properties(tlm_fixtures_setup PROPERTIES FIXTURES_SETUP tlm_fix)

  add_test(NAME tlm_gguf_api COMMAND tlm_gguf_api_test ${TLM_TEST_WORK}/edge)
  add_test(NAME tlm_gguf_vs_gguf_py COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/core/tests/compare_all.py
           $<TARGET_FILE:tlm_gguf_diff> ${TLM_TEST_WORK}/edge)
  set_tests_properties(tlm_gguf_api tlm_gguf_vs_gguf_py PROPERTIES FIXTURES_REQUIRED tlm_edge)
  if(NOT WIN32)   # every edge-case file, cut at every length and with every byte changed
    add_test(NAME tlm_gguf_corrupt COMMAND bash -c "\"$0\" \"$1\"/*.gguf" $<TARGET_FILE:tlm_gguf_corrupt_test> ${TLM_TEST_WORK}/edge)
    set_tests_properties(tlm_gguf_corrupt PROPERTIES FIXTURES_REQUIRED tlm_edge PASS_REGULAR_EXPRESSION "corrupt_test: passed")
  endif()

  add_test(NAME tlm_kernels_parity_types COMMAND tlm_kernels_parity_types ${TLM_TEST_WORK}/fixtures)
  add_test(NAME tlm_kernels_wgemv_emu COMMAND tlm_kernels_wgemv_emu ${TLM_TEST_WORK}/fixtures)
  set_tests_properties(tlm_kernels_parity_types tlm_kernels_wgemv_emu PROPERTIES
                       FIXTURES_REQUIRED tlm_fix PASS_REGULAR_EXPRESSION "PARITY PASS")
endif()
