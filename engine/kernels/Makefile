# engine/kernels: tests and compile checks for the kernel library, standalone (the main CMake build is not involved).
#
#   make test            CPU parity of every weight format + host-emulated window product + the window kernels of wave 3
#                        run whole in host emulation (kernels_emu; a few minutes on 2 cores; QUICK=1: 3 formats for the
#                        experts) (needs PY with gguf + numpy for the fixtures: pip install gguf numpy)
#   make check-cuda      device code -> PTX with clang (CUDA mode) -> SASS with CUDA 12.8's ptxas, for sm_75, sm_86,
#                        sm_89 and sm_120 (sm_120 assembled from sm_90 PTX: clang 18 has no sm_120). CUDA128 = a CUDA
#                        12.8 tree (include/, bin/ptxas, nvvm/libdevice), e.g. built from the nvidia-cuda-*-cu12==12.8
#                        wheels; CLANG_STUB = a folder with an empty curand_mtgp32_kernel.h (the wheels lack curand)
#   make check-nvcc      the whole file (host + device) with NVCC for the same four architectures
#   make check-hip       device code for gfx1100, gfx1101, gfx1102, gfx1200, gfx1201 with clang -x hip and
#                        tests/hip_shim.h (no ROCm needed); with ROCm, HIPCC=hipcc builds it for real (check-hipcc)
#   make check-rocm      the same files, the device sampler and the whole qwen4exp step (q4x_engine.cu) against real HIP
#                        headers and device libraries: AMDGPU assembly + VGPR/SGPR/scratch/occupancy per kernel
#   make gpu-test        the same parity on a real card (kernels_gpu.cu; the first GPU job)
#   make window-golden   every window width 1..16 through the window kernels, bit-identical to GOLDEN_OLD (an old engine/)
#   make referee         the referee's parity_cpu (rebuild/referee/parity, unchanged) against these headers
#   make regs            registers, stack and spills of every kernel from ptxas (after check-cuda)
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
W3HDRS   := wtc.cuh wexp_tc.cuh wexp_pipe.cuh kemu.h kcommon.cuh wgemv_epi.cuh router.cuh hc.cuh experts.cuh attn.cuh gdn.cuh glue.h step.cuh ffn.cuh ple.cuh
CC_SRCS  := tests/compile_check.cu tests/compile_check_w3.cu tests/compile_check_t.cu tests/compile_check_gaps.cu
REFEREE  ?= ../../rebuild/referee/parity

.PHONY: test-xp xp-mutants check-xp test test-gaps golden-check window-golden check-cuda check-nvcc check-hip check-hipcc check-rocm gpu-test referee grids regs clean

test: $(B)/parity_types $(B)/wgemv_emu $(B)/kernels_emu $(B)/wtc_emu $(B)/wexp_emu $(FIX)/manifest.txt
	$(B)/parity_types $(FIX)
	$(B)/wtc_emu $(FIX)
	$(B)/wexp_emu $(FIX)
	$(B)/wgemv_emu $(FIX)
	$(B)/kernels_emu $(FIX) $(if $(QUICK),--quick)

# wave 7: the kernel-gap kernels (gaps_emu), and the bit-identity guard for the kernels wave 7 extended (golden_emu built
# against GOLDEN_OLD, a copy of the engine/ tree before the change, and against this tree: the listings must be equal)
test-gaps: $(B)/gaps_emu $(FIX)/manifest.txt
	$(B)/gaps_emu $(FIX) $(if $(QUICK),--quick)

$(B)/gaps_emu: tests/gaps_emu.cpp $(HDRS) $(W3HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -Wno-missing-field-initializers -I.. -I../include $< -o $@

GOLDEN_OLD ?=
golden-check: tests/golden_emu.cpp $(HDRS) $(W3HDRS) $(FIX)/manifest.txt
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -Wno-missing-field-initializers -I.. -I../include $< -o $(B)/golden_new
	cp tests/golden_emu.cpp $(GOLDEN_OLD)/kernels/tests/golden_emu_w7.cpp
	$(CXX) $(CXXFLAGS) -w -I$(GOLDEN_OLD) -I$(GOLDEN_OLD)/include $(GOLDEN_OLD)/kernels/tests/golden_emu_w7.cpp -o $(B)/golden_old
	$(B)/golden_old $(FIX) > $(B)/golden_old.txt
	$(B)/golden_new $(FIX) > $(B)/golden_new.txt
	diff $(B)/golden_old.txt $(B)/golden_new.txt && echo "golden-check: $$(wc -l < $(B)/golden_new.txt) outputs bit-identical"

# wave 8: the window kernels at every width 1..16 (products, experts, router, FFN, mixer, DeltaNet, attention, QSA), old
# tree against this one: the listings must be equal (GOLDEN_OLD as golden-check; QUICK=1: fewer product formats)
window-golden: tests/window_golden.cpp $(HDRS) $(W3HDRS) $(FIX)/manifest.txt
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -Wno-missing-field-initializers -I.. -I../include $< -o $(B)/window_golden_new
	cp tests/window_golden.cpp $(GOLDEN_OLD)/kernels/tests/window_golden_w8.cpp
	$(CXX) $(CXXFLAGS) -w -I$(GOLDEN_OLD) -I$(GOLDEN_OLD)/include $(GOLDEN_OLD)/kernels/tests/window_golden_w8.cpp -o $(B)/window_golden_old
	$(B)/window_golden_old $(FIX) $(if $(QUICK),--quick) > $(B)/window_golden_old.txt
	$(B)/window_golden_new $(FIX) $(if $(QUICK),--quick) > $(B)/window_golden_new.txt
	diff $(B)/window_golden_old.txt $(B)/window_golden_new.txt && echo "window-golden: $$(wc -l < $(B)/window_golden_new.txt) outputs bit-identical"

# the pipelined experts (wexp_pipe.cuh, TIERLM_Q4X_EXP2=1) in host emulation: about 10 minutes, QUICK=1 two
test-xp: $(B)/wexp_pipe_emu $(FIX)/manifest.txt
	$(B)/wexp_pipe_emu $(FIX) $(if $(QUICK),--quick)
$(B)/wexp_pipe_emu: tests/wexp_pipe_emu.cpp wexp_pipe.cuh $(HDRS) $(W3HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -Wno-missing-field-initializers -I.. -I../include $< -o $@
# ... and with one side ignoring its barriers: both must fail
xp-mutants: tests/wexp_pipe_emu.cpp wexp_pipe.cuh $(FIX)/manifest.txt
	@mkdir -p $(B)
	@for k in 1 2; do $(CXX) $(CXXFLAGS) -Wno-missing-field-initializers -DTLM_XP_BREAK=$$k -I.. -I../include $< -o $(B)/xp_mut$$k || exit 1; \
	  if $(B)/xp_mut$$k $(FIX) --quick > /dev/null 2>&1; then echo "xp-mutants: $$k passed, it must not"; exit 1; else echo "xp-mutants: $$k fails, as it must"; fi; done
# their device code alone, registers and spills shown: sm_120 (byte-table decode) and sm_120a (the E2M1 conversion)
check-xp: tests/xp_compile.cu wexp_pipe.cuh $(HDRS) $(W3HDRS)
	@mkdir -p $(B) $(CLANG_STUB) && touch $(CLANG_STUB)/curand_mtgp32_kernel.h
	@for v in "sm_120 -DTLM_XP=1" "sm_120a -DTLM_XP_FORCE_CVT=1"; do set -- $$v; \
	  $(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-device-only --cuda-gpu-arch=sm_90 -isystem $(CLANG_STUB) -DTLM_NO_LAUNCH $$2 \
	    -std=c++17 -O2 -Wno-unknown-cuda-version -S $< -o $(B)/xp_$$1.ptx || exit 1; \
	  if [ $$1 = sm_120a ]; then sed -i 's/^\.version .*/.version 8.7/; s/^\.target sm_90/.target sm_120a/' $(B)/xp_$$1.ptx; fi; \
	  $(CUDA128)/bin/ptxas -arch=$$1 -O3 -v $(B)/xp_$$1.ptx -o $(B)/xp_$$1.cubin 2>&1 | grep -A3 "Compiling entry.*k_xp" | grep "Used\|spill\|rror" | sed "s/^/$$1: /"; \
	  test -f $(B)/xp_$$1.cubin || exit 1; done

$(B)/wexp_emu: tests/wexp_emu.cpp wexp_tc.cuh $(HDRS) $(W3HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -Wno-missing-field-initializers -I.. -I../include $< -o $@

$(B)/wtc_emu: tests/wtc_emu.cpp wtc.cuh $(HDRS) $(W3HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -Wno-missing-field-initializers -I.. -I../include $< -o $@

$(B)/kernels_emu: tests/kernels_emu.cpp $(HDRS) $(W3HDRS)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -I.. -I../include $< -o $@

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
check-cuda: $(CC_SRCS) $(HDRS) $(W3HDRS)
	@mkdir -p $(B) $(CLANG_STUB) && touch $(CLANG_STUB)/curand_mtgp32_kernel.h
	@for f in $(CC_SRCS); do n=$$(basename $$f .cu); for a in $(CUDA_ARCHS); do \
	  $(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-device-only --cuda-gpu-arch=$$a -isystem $(CLANG_STUB) -DTLM_NO_LAUNCH \
	    -std=c++17 -O2 -Wno-unknown-cuda-version -S $$f -o $(B)/$${n}_$$a.ptx || exit 1; done; done
	@for f in $(CC_SRCS); do n=$$(basename $$f .cu); for p in "sm_75 sm_75" "sm_86 sm_86" "sm_89 sm_89" "sm_90 sm_120"; do set -- $$p; \
	  $(CUDA128)/bin/ptxas -arch=$$2 -O3 -v $(B)/$${n}_$$1.ptx -o $(B)/$${n}_$$2.cubin 2> $(B)/$${n}_$$2.ptxas || { cat $(B)/$${n}_$$2.ptxas; exit 1; }; \
	  echo "check-cuda: $$n $$2 ok (ptxas $$($(CUDA128)/bin/ptxas --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'))"; done; done

regs:
	@for f in $(B)/*.ptxas; do python3 -I tools/ptxas_regs.py --only-issues < $$f | tail -1 | sed "s|^|$$(basename $$f .ptxas): |"; done

check-nvcc: $(CC_SRCS) $(HDRS) $(W3HDRS)
	@mkdir -p $(B)
	for f in $(CC_SRCS); do $(NVCC) -std=c++17 -O3 -c $$f -o $(B)/$$(basename $$f .cu)_nvcc.o $(NVCC_FLAGS) \
	  -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
	  -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 || exit 1; done
	@echo "check-nvcc: sm_75 sm_86 sm_89 sm_120 ok"

HIP_ARCHS := gfx1010 gfx1012 gfx1030 gfx1031 gfx1032 gfx1034 gfx1100 gfx1101 gfx1102 gfx1200 gfx1201
check-hip: $(CC_SRCS) $(HDRS) $(W3HDRS) tests/hip_shim.h
	@mkdir -p $(B)
	@for f in $(CC_SRCS); do n=$$(basename $$f .cu); for a in $(HIP_ARCHS); do \
	  $(CLANG) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$$a -DTLM_HIP -DTLM_HIP_SHIM -I.. \
	    -std=c++17 -O2 -S $$f -o $(B)/$${n}_$$a.s || exit 1; \
	  echo "check-hip: $$n $$a ok (wmma $$(grep -c v_wmma_i32_16x16x16_iu8 $(B)/$${n}_$$a.s), dot4 $$(grep -c v_dot4_i32_iu8 $(B)/$${n}_$$a.s), scratch $$(grep -c 'scratch_store\|buffer_store_dword.*off.*offen' $(B)/$${n}_$$a.s))"; done; done

check-hipcc: $(CC_SRCS) $(HDRS) $(W3HDRS)
	@mkdir -p $(B)
	for f in $(CC_SRCS); do $(HIPCC) -x hip -DTLM_HIP -std=c++17 -O3 -I.. -c $$f -o $(B)/$$(basename $$f .cu)_hipcc.o $(foreach a,$(HIP_ARCHS),--offload-arch=$(a)) || exit 1; done

# check-rocm: real HIP headers and device libraries (ROCm, or Ubuntu's libamdhip64-dev 5.7 + rocm-device-libs-17) with a
# clang new enough for gfx12 (18+), device code -> AMDGPU assembly for every kernel file, the device sampler and the
# whole qwen4exp step (q4x_engine.cu), plus q4x_engine.cu's host side. Flags as the CMake HIP build: wave32, f32
# denormals kept, no fast-math. Prints VGPR/SGPR/scratch/occupancy per file (tools/amdgpu_report.py; per kernel:
# $(B)/rocm/*.tsv). ROCM_PATH=/opt/rocm on a ROCm install; ROCM_DL = a bitcode folder with oclc_isa_version_120x.bc if
# the device libraries lack gfx12 (Ubuntu's 17 do; tools/gfx12_isa_bc.sh makes them).
HIPCLANG ?= clang++-18
ROCM_PATH ?= /opt/rocm
ROCM_DL  ?=
ROCM_FLAGS := -x hip --rocm-path=$(ROCM_PATH) $(if $(ROCM_DL),--rocm-device-lib-path=$(ROCM_DL)) -DTLM_HIP -std=c++17 -O3 \
              -mno-wavefrontsize64 -fno-gpu-flush-denormals-to-zero -fno-fast-math -Wno-unused-result -I.. -I../include
ROCM_SRCS := $(CC_SRCS) tests/sampler_compile.cu ../families/qwen4exp/q4x_engine.cu
check-rocm: $(ROCM_SRCS) $(HDRS) $(W3HDRS)
	@mkdir -p $(B)/rocm
	@for f in $(ROCM_SRCS); do n=$$(basename $$f .cu); for a in $(HIP_ARCHS); do \
	  nice $(HIPCLANG) $(ROCM_FLAGS) --offload-arch=$$a --cuda-device-only -S $$f -o $(B)/rocm/$${n}_$$a.s || exit 1; \
	  python3 -I tools/amdgpu_report.py $(B)/rocm/$${n}_$$a.s > $(B)/rocm/$${n}_$$a.tsv; \
	  python3 -I tools/amdgpu_report.py --summary $(B)/rocm/$${n}_$$a.s; done; done
	nice $(HIPCLANG) $(ROCM_FLAGS) --offload-arch=gfx1100 --cuda-host-only -O1 -c ../families/qwen4exp/q4x_engine.cu -o $(B)/rocm/q4x_engine_host.o
	@echo "check-rocm: q4x_engine.cu host side against $(ROCM_PATH)'s HIP headers ok"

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
