# tierlm engine, CPU kernels (compartment 7): standalone build. The integrator adds tlm_cpu to the main build.
#   cmake -S engine/cpu -B build-cpu -DCMAKE_BUILD_TYPE=Release && cmake --build build-cpu -j2
#   build-cpu/tlm_cpu_parity ; build-cpu/tlm_cpu_worker_test ; build-cpu/tlm_cpu_bench
cmake_minimum_required(VERSION 3.20)
project(tlm_cpu CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(Threads REQUIRED)

set(TLM_CPU_X86 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  set(TLM_CPU_X86 ON)
endif()

add_library(tlm_cpu STATIC cpu.cpp worker.cpp kern_scalar.cpp)
# engine/ too: the contracts' tensor.h includes "quant.h"
target_include_directories(tlm_cpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/..)
target_link_libraries(tlm_cpu PUBLIC Threads::Threads)
if(TLM_CPU_X86)
  target_sources(tlm_cpu PRIVATE kern_avx2.cpp kern_avx2vnni.cpp kern_avx512.cpp kern_avx512vnni.cpp)
  target_compile_definitions(tlm_cpu PRIVATE TLM_CPU_X86=1)
  # Each level's file gets its own flags; nothing else in the program is built with them (see kern.inc, linkage).
  if(MSVC)
    set_source_files_properties(kern_avx2.cpp kern_avx2vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(kern_avx512.cpp kern_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
  else()
    set(A2 -mavx2 -mfma -mf16c)
    set(A5 ${A2} -mavx512f -mavx512bw -mavx512vl -mavx512dq -mbmi2)
    set_source_files_properties(kern_avx2.cpp PROPERTIES COMPILE_OPTIONS "${A2}")
    set_source_files_properties(kern_avx2vnni.cpp PROPERTIES COMPILE_OPTIONS "${A2};-mbmi2;-mavxvnni")
    set_source_files_properties(kern_avx512.cpp PROPERTIES COMPILE_OPTIONS "${A5}")
    set_source_files_properties(kern_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "${A5};-mbmi2;-mavx512vnni")
  endif()
endif()

add_executable(tlm_cpu_parity tests/parity.cpp)
target_link_libraries(tlm_cpu_parity PRIVATE tlm_cpu)
add_executable(tlm_cpu_worker_test tests/worker_test.cpp)
target_link_libraries(tlm_cpu_worker_test PRIVATE tlm_cpu)
add_executable(tlm_cpu_bench tests/bench.cpp)
target_link_libraries(tlm_cpu_bench PRIVATE tlm_cpu)
