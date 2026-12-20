# engine/kernels: the kernel library's tests as a standalone CMake project (the integrator can add_subdirectory it).
#
#   cmake -S engine/kernels -B build-kernels [-DPython3_EXECUTABLE=python-with-gguf] && cmake --build build-kernels
#   ctest --test-dir build-kernels
#
# Options: TLM_KERNELS_CUDA (compile check for sm_75/86/89/120 with the CUDA compiler), TLM_KERNELS_HIP (the same for
# gfx1100..1102, gfx1200/1201 with hipcc / clang HIP). The Makefile next to this has the toolkit-free checks too.
cmake_minimum_required(VERSION 3.20)
project(tierlm_kernels LANGUAGES CXX)

option(TLM_KERNELS_CUDA "compile-check the device code with CUDA" OFF)
option(TLM_KERNELS_HIP "compile-check the device code with HIP" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

foreach(t parity_types wgemv_emu)
  add_executable(${t} tests/${t}.cpp)
  target_compile_options(${t} PRIVATE $<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas>)
endforeach()

find_package(Python3 COMPONENTS Interpreter)
if(Python3_FOUND)
  set(TLM_FIX ${CMAKE_CURRENT_BINARY_DIR}/fixtures)
  add_custom_command(OUTPUT ${TLM_FIX}/manifest.txt
    COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/gen_fixtures.py ${TLM_FIX}
    DEPENDS tests/gen_fixtures.py COMMENT "kernel parity fixtures (needs gguf + numpy)")
  add_custom_target(tlm_kernel_fixtures ALL DEPENDS ${TLM_FIX}/manifest.txt)
  enable_testing()
  add_test(NAME kernels_parity_types COMMAND parity_types ${TLM_FIX})
  add_test(NAME kernels_wgemv_emu COMMAND wgemv_emu ${TLM_FIX})
  set_tests_properties(kernels_parity_types kernels_wgemv_emu PROPERTIES PASS_REGULAR_EXPRESSION "PARITY PASS")
endif()

if(TLM_KERNELS_CUDA)
  enable_language(CUDA)
  add_library(tlm_kernels_cuda_check OBJECT tests/compile_check.cu)
  set_target_properties(tlm_kernels_cuda_check PROPERTIES CUDA_ARCHITECTURES "75;86;89;120")
  add_executable(kernels_gpu tests/kernels_gpu.cu)
  set_target_properties(kernels_gpu PROPERTIES CUDA_ARCHITECTURES "75;86;89;120")
  if(Python3_FOUND)
    add_test(NAME kernels_gpu COMMAND kernels_gpu ${TLM_FIX})
    set_tests_properties(kernels_gpu PROPERTIES PASS_REGULAR_EXPRESSION "PARITY PASS")
  endif()
endif()

if(TLM_KERNELS_HIP)
  enable_language(HIP)
  add_library(tlm_kernels_hip_check OBJECT tests/compile_check.cu)
  set_source_files_properties(tests/compile_check.cu PROPERTIES LANGUAGE HIP)
  set_target_properties(tlm_kernels_hip_check PROPERTIES HIP_ARCHITECTURES "gfx1100;gfx1101;gfx1102;gfx1200;gfx1201")
  target_compile_definitions(tlm_kernels_hip_check PRIVATE TLM_HIP)
endif()
