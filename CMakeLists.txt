cmake_minimum_required(VERSION 3.24)
# Default to an optimised build. This must come before project(), because with MSVC
# CMake otherwise quietly picks Debug, which is ~10x slower.
if(NOT DEFINED CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type")
endif()
project(tierlm VERSION 0.9.12 LANGUAGES C CXX)
set(TIERLM_VERSION "${PROJECT_VERSION}" CACHE STRING "Version shown in the app")
# A developer build (scripts\dev-update.bat passes "dev") shows which version it is a development copy of.
if(TIERLM_VERSION STREQUAL "dev")
  set(TIERLM_VERSION "${PROJECT_VERSION}-dev")
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(MSVC)
  # Read sources as UTF-8. Only for the C/C++ compiler: NVIDIA's nvcc needs it passed through as -Xcompiler.
  add_compile_options("$<$<COMPILE_LANGUAGE:C,CXX>:/utf-8>" "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")
endif()

# Device backends (ggml). CPU is always built.
option(TIERLM_CUDA   "Build the CUDA backend (NVIDIA)"          OFF)
option(TIERLM_VULKAN "Build the Vulkan backend (Intel/AMD/NVIDIA)" OFF)
# The processor engine is ours, one file for every 64-bit Intel or AMD CPU (tierlm-cpu, src/cpu_engine.cpp): it picks its
# code for the CPU when it starts. ggml's own CPU engines are built only to compare with (TIERLM_GGML_CPU=ON).
option(TIERLM_GGML_CPU "Also build ggml's CPU engines, to compare with (tierlm-cpu-check, TIERLM_OWN_CPU=0)" OFF)
set(GGML_CPU ${TIERLM_GGML_CPU} CACHE BOOL "" FORCE)
# Portable builds (for releases): the card engines become separate files too. A GPU engine that can't load (CUDA without an NVIDIA driver)
# is skipped. On Windows the C runtime is built in, so no Visual C++ redistributable is needed.
# Other builds are one program each, tuned for the build machine's CPU.
option(TIERLM_PORTABLE "Build binaries for distribution (all CPU generations, engines as separate files)" OFF)
if(TIERLM_PORTABLE)
  set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
  set(GGML_BACKEND_DL ON CACHE BOOL "" FORCE)
  set(GGML_CPU_ALL_VARIANTS ${TIERLM_GGML_CPU} CACHE BOOL "" FORCE)
  set(BUILD_SHARED_LIBS ON CACHE BOOL "" FORCE)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
else()
  set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
endif()
# Programs and engine files all in the build folder, where ggml looks for the engines.
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_BUILD_RPATH "$ORIGIN")
set(GGML_CUDA   ${TIERLM_CUDA}   CACHE BOOL "" FORCE)
# CUDA graphs: the GPU replays a whole step's kernels in one launch instead of launching each op (ggml leaves this
# off outside llama.cpp). tierlm's graphs keep their shapes from token to token, which this needs (see kv_span).
set(GGML_CUDA_GRAPHS ON CACHE BOOL "" FORCE)
# Flash attention kernels for the context memory types tierlm offers (ggml's default set has no 5-bit).
set(GGML_CUDA_FA_QUANTS "q4_0-q4_0;q5_0-q5_0;q8_0-q8_0;f16-f16;bf16-bf16" CACHE STRING "" FORCE)
set(GGML_VULKAN ${TIERLM_VULKAN} CACHE BOOL "" FORCE)
# CPU threads: OpenMP (the default), or ggml's own thread pool, which tierlm keeps ready between the many small CPU
# steps of a split model (see set_n_threads in src/backends.cpp). OFF to try the thread pool.
option(TIERLM_OPENMP "CPU threads through OpenMP (OFF: ggml's thread pool, kept ready between steps)" ON)
set(GGML_OPENMP ${TIERLM_OPENMP} CACHE BOOL "" FORCE)
add_subdirectory(third_party/ggml)

# Windows builds with CUDA load NVIDIA's driver DLL (nvcuda.dll) only when it is first needed, which is only
# after an NVIDIA GPU has been found. Without this, the same program wouldn't even start on a PC with an Intel
# or AMD GPU, so one download couldn't serve everyone.
# (With engines as separate files, as in release builds, the CUDA engine file simply fails to load instead.)
if(MSVC AND TIERLM_CUDA AND NOT GGML_BACKEND_DL)
  add_link_options(/DELAYLOAD:nvcuda.dll)
  link_libraries(delayimp)
endif()

# Windows' DXGI (src/gpumem.cpp asks it how much of a card's memory is this program's own) is loaded when first asked,
# not at start: the tools that never ask, and a run with TIERLM_ROOM_CHECK=0, stay without it.
if(MSVC)
  add_link_options(/DELAYLOAD:dxgi.dll)
  link_libraries(delayimp)
endif()

add_library(tierlm_core STATIC src/model_map.cpp src/planner.cpp src/tokenizer.cpp src/model/load.cpp src/model/state.cpp src/model/attn.cpp src/model/ffn.cpp src/model/build.cpp src/model/dsv4.cpp src/model/ink.cpp src/model/mtp.cpp src/model/stream.cpp src/model/kv.cpp src/model/step.cpp src/model/live.cpp src/core/placement.cpp src/platform/mapped_file_posix.cpp src/platform/mapped_file_win.cpp src/gguf_split.cpp src/gguf_read.cpp src/speculate.cpp src/sampler.cpp src/backends.cpp src/encoder.cpp src/vision.cpp src/image.cpp src/linktest.cpp src/gpumem.cpp src/dflash.cpp src/model_dflash.cpp src/model_lend.cpp src/card_mem.cpp src/card_dev.cpp src/ggml_calls.cpp src/tmem.cpp src/tensor_tab.cpp src/model_engine.cpp src/ssd_keep.cpp src/ram_pool.cpp)
target_include_directories(tierlm_core PUBLIC src)
if(NOT TIERLM_NEW_ENGINE)   # (tierlm's own GGUF reader, src/gguf_read.cpp's; tlm_engine has it too)
  target_sources(tierlm_core PRIVATE engine/core/gguf.cpp engine/core/gguf_types.cpp src/platform/file_map_posix.cpp src/platform/file_map_win.cpp)
endif()
target_include_directories(tierlm_core PRIVATE third_party/json)   # (src/dflash.cpp: a drafter's config.json)
target_include_directories(tierlm_core PRIVATE engine/include engine)   # (src/model/load.cpp: check P lines with tlm/tensor.h)
target_link_libraries(tierlm_core PUBLIC ggml)
set_source_files_properties(src/card_mem.cpp src/card_dev.cpp src/tmem.cpp PROPERTIES INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ggml/src")   # (ggml-backend-impl.h: our memory handed out as a ggml buffer)
if(WIN32)
  target_link_libraries(tierlm_core PUBLIC dxgi)   # (gpumem.cpp: this program's own share of a card's memory)
endif()
# Which NVIDIA generations this build's CUDA engine has code for, so tierlm can send a card it can't run to Vulkan
# instead of failing (see hide_unsupported_cuda in src/backends.cpp). Unset (ggml's own default list): no check.
if(TIERLM_CUDA AND CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES "native|all")
  string(REPLACE ";" "," TIERLM_CUDA_ARCH_LIST "${CMAKE_CUDA_ARCHITECTURES}")
  target_compile_definitions(tierlm_core PRIVATE TIERLM_CUDA_ARCHS="${TIERLM_CUDA_ARCH_LIST}")
endif()

# The new Qwen4 step (engine/families/qwen4exp, compartment 4): ggml-free, one source for CUDA and HIP. With it,
# TIERLM_ENGINE=2 at run time sends the reply steps, guess checks and short windows the token engine took to the new
# step; TIERLM_ENGINE unset, 0 or 1 is unchanged. CUDA builds (TIERLM_CUDA) and ROCm builds (GGML_HIP=ON, ggml's AMD
# engine in this build: Linux, or scripts\build-rocm-engine.bat on Windows); a build with neither leaves it out.
option(TIERLM_Q4X_ENGINE "Build the new ggml-free Qwen4 step (TIERLM_ENGINE=2 at run time)" OFF)
if(TIERLM_Q4X_ENGINE AND TIERLM_CUDA)
  # Every target from here on (the tools link tlm_qwen4exp through tierlm_core) must use the same CUDA runtime as
  # ggml-cuda: the shared cudart64_12.dll unless GGML_STATIC. CMake's default is the static runtime, and mixing the two
  # fails to link on Windows (LNK2005, the 5090 on Dec 20). Set before enable_language so the tools pick it up.
  if(GGML_STATIC)
    set(CMAKE_CUDA_RUNTIME_LIBRARY Static)
  else()
    set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
  endif()
  enable_language(CUDA)
  add_library(tlm_qwen4exp STATIC engine/families/qwen4exp/q4x_engine.cu engine/families/qwen4exp/family.cpp engine/core/backend_gpu.cu engine/core/vision_gpu.cu)
  target_include_directories(tlm_qwen4exp PUBLIC engine engine/include)
  target_compile_features(tlm_qwen4exp PUBLIC cxx_std_17)
  if(CMAKE_CUDA_ARCHITECTURES AND NOT CMAKE_CUDA_ARCHITECTURES MATCHES "native|all")
    set_property(TARGET tlm_qwen4exp PROPERTY CUDA_ARCHITECTURES ${CMAKE_CUDA_ARCHITECTURES})
  else()
    set_property(TARGET tlm_qwen4exp PROPERTY CUDA_ARCHITECTURES 75 86 89 120)
  endif()
  target_compile_options(tlm_qwen4exp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-relaxed-constexpr>)
  # several generations of card: compiled side by side, not one after another (10 minutes on the 5090 PC, Dec 23)
  get_target_property(TLM_Q4X_ARCHS tlm_qwen4exp CUDA_ARCHITECTURES)
  list(LENGTH TLM_Q4X_ARCHS TLM_Q4X_NARCHS)
  if(TLM_Q4X_NARCHS GREATER 1)
    target_compile_options(tlm_qwen4exp PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--threads=4>)
  endif()
  # (developers: only the weight types of the files at hand, for a quick build; never for a release)
  option(TIERLM_Q4X_DEV_TYPES "Build the new step's kernels for a few weight types only" OFF)
  if(TIERLM_Q4X_DEV_TYPES)
    target_compile_definitions(tlm_qwen4exp PRIVATE TLM_DEV_TYPES=1)
  endif()
  # ggml-cuda links the shared CUDA runtime (cudart64_12.dll); CMake's default for a CUDA target is the static one, and
  # both in one program fail to link on Windows (LNK2005, seen on the 5090 on Dec 20). Use the same runtime ggml-cuda uses.
  if(GGML_STATIC)
    set_property(TARGET tlm_qwen4exp PROPERTY CUDA_RUNTIME_LIBRARY Static)
  else()
    set_property(TARGET tlm_qwen4exp PROPERTY CUDA_RUNTIME_LIBRARY Shared)
  endif()
  target_link_libraries(tierlm_core PRIVATE tlm_qwen4exp)
  target_compile_definitions(tierlm_core PRIVATE TIERLM_Q4X_ENGINE=1)
  target_include_directories(tierlm_core PRIVATE engine)
elseif(TIERLM_Q4X_ENGINE AND GGML_HIP)
  # AMD: the same source as HIP, for RDNA1 (RX 5000: gfx1010/1012), RDNA2 (RX 6000: gfx1030-1034), RDNA3 (RX 7000:
  # gfx1100-1102) and RDNA4 (RX 9000: gfx1200/1201), the cards in scope (HANDOFF.md); ggml's own AMD engine keeps its wider list (AMDGPU_TARGETS / GPU_TARGETS).
  # Wave32 (engine/gpu.h's TLM_WS), f32 denormals kept (the device sampler needs them), no fast-math.
  set(TIERLM_Q4X_HIP_ARCHS "gfx1010;gfx1012;gfx1030;gfx1031;gfx1032;gfx1034;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201" CACHE STRING "AMD targets of the new Qwen4 step")
  # Targets that only link HIP code (tierlm_core and the programs, through tlm_qwen4exp) need an architecture list
  # too: ggml's (AMDGPU_TARGETS / GPU_TARGETS) when given, else the step's. None comes from the build machine's card.
  if(NOT CMAKE_HIP_ARCHITECTURES)
    if(GPU_TARGETS)
      set(CMAKE_HIP_ARCHITECTURES ${GPU_TARGETS})
    elseif(AMDGPU_TARGETS)
      set(CMAKE_HIP_ARCHITECTURES ${AMDGPU_TARGETS})
    else()
      set(CMAKE_HIP_ARCHITECTURES ${TIERLM_Q4X_HIP_ARCHS})
    endif()
  endif()
  enable_language(HIP)
  set_property(TARGET tierlm_core PROPERTY HIP_ARCHITECTURES ${CMAKE_HIP_ARCHITECTURES})
  find_package(hip REQUIRED)
  add_library(tlm_qwen4exp STATIC engine/families/qwen4exp/q4x_engine.cu engine/families/qwen4exp/family.cpp engine/core/backend_gpu.cu engine/core/vision_gpu.cu)
  set_source_files_properties(engine/families/qwen4exp/q4x_engine.cu engine/core/backend_gpu.cu engine/core/vision_gpu.cu PROPERTIES LANGUAGE HIP)
  target_include_directories(tlm_qwen4exp PUBLIC engine engine/include)
  target_compile_features(tlm_qwen4exp PUBLIC cxx_std_17)
  set_property(TARGET tlm_qwen4exp PROPERTY HIP_ARCHITECTURES ${TIERLM_Q4X_HIP_ARCHS})
  set_property(TARGET tlm_qwen4exp PROPERTY HIP_STANDARD 17)
  target_compile_definitions(tlm_qwen4exp PRIVATE TLM_HIP=1)
  target_compile_options(tlm_qwen4exp PRIVATE
    $<$<COMPILE_LANGUAGE:HIP>:-O3 -mno-wavefrontsize64 -fno-gpu-flush-denormals-to-zero -fno-fast-math -Wno-unused-result>)
  target_link_libraries(tlm_qwen4exp PUBLIC hip::host)
  # tlm_q4x_check (scripts/check-cards.bat amd): the same file for the same cards in 4 groups, compiled side by side. clang takes the
  # cards of one file one after another (22 minutes for the 11 on the 5090 PC, Dec 23). Nothing links these.
  add_custom_target(tlm_q4x_check)
  foreach(g RANGE 3)
    set(TLM_G_ARCHS "")
    set(k 0)
    foreach(a IN LISTS TIERLM_Q4X_HIP_ARCHS)
      math(EXPR r "${k} % 4")
      if(r EQUAL g)
        list(APPEND TLM_G_ARCHS ${a})
      endif()
      math(EXPR k "${k} + 1")
    endforeach()
    if(TLM_G_ARCHS)
      add_library(tlm_q4x_check_${g} OBJECT EXCLUDE_FROM_ALL engine/families/qwen4exp/q4x_engine.cu engine/core/vision_gpu.cu)
      target_include_directories(tlm_q4x_check_${g} PRIVATE engine engine/include)
      target_compile_features(tlm_q4x_check_${g} PRIVATE cxx_std_17)
      set_target_properties(tlm_q4x_check_${g} PROPERTIES HIP_ARCHITECTURES "${TLM_G_ARCHS}" HIP_STANDARD 17)
      target_compile_definitions(tlm_q4x_check_${g} PRIVATE TLM_HIP=1)
      target_compile_options(tlm_q4x_check_${g} PRIVATE $<TARGET_PROPERTY:tlm_qwen4exp,COMPILE_OPTIONS>)
      target_link_libraries(tlm_q4x_check_${g} PRIVATE hip::host)
      add_dependencies(tlm_q4x_check tlm_q4x_check_${g})
    endif()
  endforeach()
  target_link_libraries(tierlm_core PRIVATE tlm_qwen4exp)
  target_compile_definitions(tierlm_core PRIVATE TIERLM_Q4X_ENGINE=1)
  target_include_directories(tierlm_core PRIVATE engine)
elseif(TIERLM_Q4X_ENGINE)
  message(STATUS "TIERLM_Q4X_ENGINE: needs a CUDA (TIERLM_CUDA) or ROCm (GGML_HIP) build; left out")
endif()
# tlm_backend_test: the card's memory, copies and mapped memory through tlm/backend.h (needs a card; a few hundred MB of it)
if(TARGET tlm_qwen4exp)
  add_executable(tlm_backend_test EXCLUDE_FROM_ALL engine/core/tests/backend_test.cpp)
  target_link_libraries(tlm_backend_test PRIVATE tlm_qwen4exp)
endif()

# tierlm's processor engine, one library for every x86-64 processor (tierlm-cpu.dll): the kernels (engine/cpu: plain,
# AVX2, AVX-512, picked at run time; C++20 for std::atomic wait/notify), the worker that answers the card's RAM experts,
# and the "CPU" device the older graphs use (src/cpu_engine.cpp).
if(TRUE)
  find_package(Threads REQUIRED)
  # (its own file in portable builds; in one-program builds it is linked in, so there is one copy of ggml's base code)
  if(BUILD_SHARED_LIBS)
    set(TLM_CPU_KIND SHARED)
  else()
    set(TLM_CPU_KIND STATIC)
  endif()
  add_library(tlm_q4x_cpu ${TLM_CPU_KIND} engine/cpu/cpu.cpp engine/cpu/worker.cpp engine/cpu/embed_cpu.cpp engine/cpu/kern_scalar.cpp src/cpu_engine.cpp)
  set_target_properties(tlm_q4x_cpu PROPERTIES OUTPUT_NAME tierlm-cpu PREFIX "" WINDOWS_EXPORT_ALL_SYMBOLS ON)
  target_compile_definitions(tlm_q4x_cpu PRIVATE TIERLM_CPU_BUILD=1)
  if(NOT BUILD_SHARED_LIBS)
    target_compile_definitions(tlm_q4x_cpu PUBLIC TIERLM_CPU_STATIC=1)
  endif()
  target_include_directories(tlm_q4x_cpu PUBLIC engine engine/include PRIVATE src third_party/ggml/src)
  target_link_libraries(tlm_q4x_cpu PRIVATE ggml-base)
  set_target_properties(tlm_q4x_cpu PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON)
  target_link_libraries(tlm_q4x_cpu PUBLIC Threads::Threads)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
    target_sources(tlm_q4x_cpu PRIVATE engine/cpu/kern_avx2.cpp engine/cpu/kern_avx2vnni.cpp engine/cpu/kern_avx512.cpp engine/cpu/kern_avx512vnni.cpp)
    target_compile_definitions(tlm_q4x_cpu PRIVATE TLM_CPU_X86=1)
    if(MSVC)
      set_source_files_properties(engine/cpu/kern_avx2.cpp engine/cpu/kern_avx2vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
      set_source_files_properties(engine/cpu/kern_avx512.cpp engine/cpu/kern_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    else()
      set_source_files_properties(engine/cpu/kern_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
      set_source_files_properties(engine/cpu/kern_avx2vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mbmi2;-mavxvnni")
      set_source_files_properties(engine/cpu/kern_avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mbmi2")
      set_source_files_properties(engine/cpu/kern_avx512vnni.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mbmi2;-mavx512vnni")
    endif()
  endif()
  target_link_libraries(tierlm_core PRIVATE tlm_q4x_cpu)
endif()

# The new ggml-free engine (engine/, rebuild/plan/PLAN.md): the static library tlm_engine and its tests (ctest), and
# Model::step asking the family registry first (src/model/step.cpp; TIERLM_NEW_ENGINE=0 at run time skips it). OFF:
# nothing here is added and the build is the same as before.
option(TIERLM_NEW_ENGINE "Build the new ggml-free engine (tlm_engine) into tierlm_core, with its tests" OFF)
if(TIERLM_NEW_ENGINE)
  enable_testing()
  add_subdirectory(engine)
  target_link_libraries(tierlm_core PRIVATE tlm_engine)
  target_compile_definitions(tierlm_core PRIVATE TIERLM_NEW_ENGINE=1)
endif()

# Every operation on our processor engine and on ggml's, results and time side by side.
add_executable(tierlm-cpu-check EXCLUDE_FROM_ALL tools/cpu_check.cpp)
target_link_libraries(tierlm-cpu-check PRIVATE tlm_q4x_cpu ggml)
target_include_directories(tierlm-cpu-check PRIVATE src)

foreach(tool inspect plan tok_test logits run bench embed vision)
  string(REPLACE "_" "-" name ${tool})
  add_executable(tierlm-${name} tools/${tool}.cpp)
  target_link_libraries(tierlm-${name} PRIVATE tierlm_core)
endforeach()

# Test helper for the chat formats (tests/harmony_test.py)
add_executable(tierlm-chat-check tools/chat_check.cpp)
target_include_directories(tierlm-chat-check PRIVATE third_party/json)

# Test helper: with -DGGML_RPC=ON, serves the CPU as a stand-in GPU so VRAM/RAM splitting can be tested anywhere.
if(GGML_RPC AND NOT GGML_BACKEND_DL)
  add_executable(tierlm-rpc-server tools/rpc_server.cpp)
  target_link_libraries(tierlm-rpc-server PRIVATE ggml)
endif()

# (developers: the DFlash 2 drafter's graph against tests/dflash_ref.py)
add_executable(tierlm-dflash-check tools/dflash_check.cpp)
target_link_libraries(tierlm-dflash-check PRIVATE tierlm_core)

# (developers: the GPU's matrix products for replies' steps, timed and checked against the CPU)
add_executable(tierlm-kbench tools/kbench.cpp)
target_link_libraries(tierlm-kbench PRIVATE tierlm_core)

add_executable(tierlm-kv tools/kv.cpp)
target_link_libraries(tierlm-kv PRIVATE tierlm_core)

add_executable(tierlm-devices tools/devices.cpp)
target_link_libraries(tierlm-devices PRIVATE tierlm_core)
# (developers: ggml's sparse attention against the masked one, on this build's GPU)
add_executable(tierlm-attn-check tools/attn_check.cpp)
target_link_libraries(tierlm-attn-check PRIVATE tierlm_core)

# Web server + dashboard (third_party/httplib and third_party/json are single-header, MIT licensed)
find_package(Threads REQUIRED)
add_executable(tierlm-server tools/server.cpp)
target_include_directories(tierlm-server PRIVATE third_party/httplib third_party/json)
target_link_libraries(tierlm-server PRIVATE tierlm_core Threads::Threads ${CMAKE_DL_LIBS})
target_compile_definitions(tierlm-server PRIVATE TIERLM_VERSION="${TIERLM_VERSION}")
# (0.9.11) the CUDA toolkit tierlm's CUDA engine was built with, for the summary line ("CUDA 12.9, driver 591.44")
if(TIERLM_CUDA)
  find_package(CUDAToolkit QUIET)
  if(CUDAToolkit_FOUND)
    target_compile_definitions(tierlm-server PRIVATE TIERLM_CUDA_TOOLKIT="${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
  endif()
endif()
target_compile_definitions(tierlm-devices PRIVATE TIERLM_VERSION="${TIERLM_VERSION}")
if(WIN32)
  target_compile_definitions(tierlm-server PRIVATE NOMINMAX _WIN32_WINNT=0x0A00)
  if(MSVC)
    target_compile_options(tierlm-server PRIVATE /bigobj)
  endif()
  target_link_libraries(tierlm-server PRIVATE ws2_32 ole32 shell32 uuid)
endif()
