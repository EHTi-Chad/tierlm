# engine/kernels: tests and compile checks for the kernel library, standalone (the main CMake build is not involved).
#
#   make test            CPU parity of every weight format + host-emulated window product (needs PY with gguf + numpy
#                        for the fixtures: pip install gguf numpy)
#   make check-cuda      device code -> PTX with clang (CUDA mode) -> SASS with CUDA 12.8's ptxas, for sm_75, sm_86,
#                        sm_89 and sm_120 (sm_120 assembled from sm_90 PTX: clang 18 has no sm_120). CUDA128 = a CUDA
#                        12.8 tree (include/, bin/ptxas, nvvm/libdevice), e.g. built from the nvidia-cuda-*-cu12==12.8
#                        wheels; CLANG_STUB = a folder with an empty curand_mtgp32_kernel.h (the wheels lack curand)
#   make check-nvcc      the whole file (host + device) with NVCC for the same four architectures
#   make check-hip       device code for gfx1100, gfx1101, gfx1102, gfx1200, gfx1201 with clang -x hip and
#                        tests/hip_shim.h (no ROCm needed); with ROCm, HIPCC=hipcc builds it for real (check-hipcc)
#   make gpu-test        the same parity on a real card (kernels_gpu.cu; the first GPU job)
#   make referee         the referee's parity_cpu (rebuild/referee/parity, unchanged) against these headers
#
# Kept lean on purpose: no parallel jobs, one translation unit per target.

PY       ?= python3
CXX      ?= g++
CLANG    ?= clang++
NVCC     ?= nvcc
HIPCC    ?= hipcc
CUDA128  ?= /usr/local/cuda-12.8
CLANG_STUB ?= build/stub
B        ?= build
FIX      ?= $(B)/fixtures
CXXFLAGS ?= -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas
HDRS     := ../quant.h ../wdot.cuh ../gpu.h iq_grids.h wgemv.cuh tests/fixtures.h
REFEREE  ?= ../../rebuild/referee/parity

.PHONY: test check-cuda check-nvcc check-hip check-hipcc gpu-test referee grids clean

test: $(B)/parity_types $(B)/wgemv_emu $(FIX)/manifest.txt
	$(B)/parity_types $(FIX)
	$(B)/wgemv_emu $(FIX)

$(B)/parity_types: tests/parity_types.cpp $(HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) $< -o $@

$(B)/wgemv_emu: tests/wgemv_emu.cpp $(HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) $< -o $@

$(FIX)/manifest.txt: tests/gen_fixtures.py
	$(PY) -I tests/gen_fixtures.py $(FIX)

grids:                                      # regenerate iq_grids.h (needs gguf); the output must not change
	$(PY) -I tools/gen_iq_grids.py iq_grids.h

CUDA_ARCHS := sm_75 sm_86 sm_89 sm_90
check-cuda: tests/compile_check.cu $(HDRS)
	@mkdir -p $(B) $(CLANG_STUB) && touch $(CLANG_STUB)/curand_mtgp32_kernel.h
	@for a in $(CUDA_ARCHS); do \
	  $(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-device-only --cuda-gpu-arch=$$a -isystem $(CLANG_STUB) -DTLM_NO_LAUNCH \
	    -std=c++17 -O2 -Wno-unknown-cuda-version -S $< -o $(B)/cc_$$a.ptx || exit 1; done
	@for p in "sm_75 sm_75" "sm_86 sm_86" "sm_89 sm_89" "sm_90 sm_120"; do set -- $$p; \
	  $(CUDA128)/bin/ptxas -arch=$$2 -O3 $(B)/cc_$$1.ptx -o $(B)/cc_$$2.cubin || exit 1; \
	  echo "check-cuda: $$2 ok (ptxas $$($(CUDA128)/bin/ptxas --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'))"; done

check-nvcc: tests/compile_check.cu $(HDRS)
	@mkdir -p $(B)
	$(NVCC) -std=c++17 -O3 -c $< -o $(B)/cc_nvcc.o $(NVCC_FLAGS) \
	  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
	  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120
	@echo "check-nvcc: sm_75 sm_86 sm_89 sm_120 ok"

HIP_ARCHS := gfx1100 gfx1101 gfx1102 gfx1200 gfx1201
check-hip: tests/compile_check.cu $(HDRS) tests/hip_shim.h
	@mkdir -p $(B)
	@for a in $(HIP_ARCHS); do \
	  $(CLANG) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$$a -DTLM_HIP -DTLM_HIP_SHIM -I.. \
	    -std=c++17 -O2 -S $< -o $(B)/cc_$$a.s || exit 1; \
	  echo "check-hip: $$a ok (wmma $$(grep -c v_wmma_i32_16x16x16_iu8 $(B)/cc_$$a.s), dot4 $$(grep -c v_dot4_i32_iu8 $(B)/cc_$$a.s))"; done

check-hipcc: tests/compile_check.cu $(HDRS)
	@mkdir -p $(B)
	$(HIPCC) -x hip -std=c++17 -O3 -c $< -o $(B)/cc_hipcc.o $(foreach a,$(HIP_ARCHS),--offload-arch=$(a))

# the first GPU job (on a machine with a card): window product, activation quantizer and tile MMA on the device
gpu-test: tests/kernels_gpu.cu tests/compile_check.cu $(HDRS) $(FIX)/manifest.txt
	@mkdir -p $(B)
	$(NVCC) -std=c++17 -O3 $< -o $(B)/kernels_gpu $(NVCC_FLAGS) \
	  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
	  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120
	$(B)/kernels_gpu $(FIX)

referee: $(FIX)/manifest.txt
	@mkdir -p $(B)
	$(CXX) -O2 -std=c++17 -w -I.. -I$(REFEREE) $(REFEREE)/parity_cpu.cpp -o $(B)/referee_parity_cpu
	$(B)/referee_parity_cpu $(FIX)

clean:
	rm -rf $(B)
