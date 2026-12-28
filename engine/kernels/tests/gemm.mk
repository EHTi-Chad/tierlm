# Prompt (prefill) kernels, compartment 5: tests and compile checks, standalone. Run from engine/kernels:
#
#   make -f tests/gemm.mk test        host-emulated parity (tests/gemm_emu.cpp; QUICK=1 for the short list); no Python
#   make -f tests/gemm.mk check-cuda  clang (CUDA mode) -> PTX -> CUDA 12.8 ptxas for sm_75, sm_86, sm_89, sm_120 (sm_120
#                                     assembled from sm_90 PTX: clang 18 has no sm_120), as the Makefile's check-cuda
#   make -f tests/gemm.mk check-hip   gfx1100, gfx1101, gfx1102, gfx1200, gfx1201 with tests/hip_shim.h (no ROCm needed)
#   make -f tests/gemm.mk check-host  host pass with the launch helper (clang --cuda-host-only, syntax only)
#   make -f tests/gemm.mk regs        registers / spills / occupancy per kernel from the ptxas output (after check-cuda)
#   make -f tests/gemm.mk check-nvcc  the whole file with NVCC (on a machine with CUDA)
#
# One translation unit a target, no parallel jobs.
CXX      ?= g++
CLANG    ?= clang++
NVCC     ?= nvcc
CUDA128  ?= /usr/local/cuda-12.8
CLANG_STUB ?= build/p5/stub
B        ?= build/p5
CXXFLAGS ?= -O1 -std=c++17 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas
HDRS     := ../quant.h ../wdot.cuh ../gpu.h kemu.h kcommon.cuh mma_rows.cuh attn.cuh gdn.cuh gemm.cuh prefill_moe.cuh prefill_attn.cuh prefill_gdn.cuh
SRC      := tests/gemm_compile_check.cu

.PHONY: test check-cuda check-hip check-host check-nvcc regs

test: $(B)/gemm_emu
	$(B)/gemm_emu $(if $(QUICK),--quick)

$(B)/gemm_emu: tests/gemm_emu.cpp $(HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -I.. -I../include $< -o $@

check-cuda: $(SRC) $(HDRS)
	@mkdir -p $(B) $(CLANG_STUB) && touch $(CLANG_STUB)/curand_mtgp32_kernel.h
	@for a in sm_75 sm_86 sm_89 sm_90; do \
	  $(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-device-only --cuda-gpu-arch=$$a -isystem $(CLANG_STUB) -DTLM_NO_LAUNCH \
	    -std=c++17 -O2 -Wno-unknown-cuda-version -S $(SRC) -o $(B)/gemm_$$a.ptx || exit 1; done
	@for p in "sm_75 sm_75" "sm_86 sm_86" "sm_89 sm_89" "sm_90 sm_120"; do set -- $$p; \
	  $(CUDA128)/bin/ptxas -arch=$$2 -O3 -v $(B)/gemm_$$1.ptx -o $(B)/gemm_$$2.cubin 2> $(B)/gemm_$$2.ptxas || { cat $(B)/gemm_$$2.ptxas; exit 1; }; \
	  echo "check-cuda: $$2 ok, mma.sync in PTX: $$(grep -c 'mma.sync' $(B)/gemm_$$1.ptx), spills: $$(grep -c '[1-9][0-9]* bytes spill' $(B)/gemm_$$2.ptxas)"; done

check-hip: $(SRC) $(HDRS) tests/hip_shim.h
	@mkdir -p $(B)
	@for a in gfx1100 gfx1101 gfx1102 gfx1200 gfx1201; do \
	  $(CLANG) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$$a -DTLM_HIP -DTLM_HIP_SHIM -I.. \
	    -std=c++17 -O2 -S $(SRC) -o $(B)/gemm_$$a.s || exit 1; \
	  echo "check-hip: $$a ok (wmma $$(grep -c v_wmma_i32_16x16x16_iu8 $(B)/gemm_$$a.s), dot4 $$(grep -c v_dot4_i32_iu8 $(B)/gemm_$$a.s), scratch $$(grep -c 'scratch_store' $(B)/gemm_$$a.s))"; done

check-host: tests/gemm_host_check.cu $(HDRS)
	@mkdir -p $(CLANG_STUB) && touch $(CLANG_STUB)/curand_mtgp32_kernel.h
	$(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-host-only -isystem $(CLANG_STUB) -std=c++17 -Wno-unknown-cuda-version -I.. \
	  -fsyntax-only tests/gemm_host_check.cu && echo "check-host: ok"

regs:
	@python3 -I tests/gemm_regs.py $(B)/gemm_sm_75.ptxas $(B)/gemm_sm_86.ptxas $(B)/gemm_sm_89.ptxas $(B)/gemm_sm_120.ptxas

check-nvcc: $(SRC) $(HDRS)
	@mkdir -p $(B)
	$(NVCC) -std=c++17 -O3 -c $(SRC) -o $(B)/gemm_nvcc.o $(NVCC_FLAGS) \
	  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
	  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120
	@echo "check-nvcc: sm_75 sm_86 sm_89 sm_120 ok"
