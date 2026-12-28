# The RAM-expert mailbox (mailbox.cuh, ../core/expert_home.*, ../cpu worker): host-emulated test and compile checks.
# Standalone (the main build and ./Makefile are not involved); run from engine/kernels:
#
#   make -f tests/mailbox_test.mk test         mailbox_emu: split layer vs all-on-card vs float reference (a few minutes
#                                              on 2 cores; QUICK=1 fewer windows)
#   make -f tests/mailbox_test.mk check-cuda   clang -> PTX -> CUDA 12.8 ptxas: sm_75, sm_86, sm_89, sm_120 (from sm_90 PTX)
#   make -f tests/mailbox_test.mk check-hip    clang -x hip with tests/hip_shim.h: gfx1100, gfx1101, gfx1102, gfx1200, gfx1201
#   make -f tests/mailbox_test.mk check-host   the host launch helpers against the CUDA runtime headers
CXX      ?= g++
CLANG    ?= clang++
CUDA128  ?= /usr/local/cuda-12.8
CLANG_STUB ?= build/stub
B        ?= build
CXXFLAGS ?= -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas
HDRS     := mailbox.cuh experts.cuh kcommon.cuh kemu.h mma_rows.cuh wgemv.cuh ../wdot.cuh ../gpu.h ../quant.h ../include/tlm/mailbox.h
CORE     := ../core/expert_home.h ../core/expert_home.cpp
CPULIB   := ../cpu/build/libtlm_cpu.a

.PHONY: test check-cuda check-hip check-host

test: $(B)/mailbox_emu
	$(B)/mailbox_emu $(if $(QUICK),--quick)

$(CPULIB): FORCE
	$(MAKE) -C ../cpu build/libtlm_cpu.a
FORCE:

$(B)/mailbox_emu: tests/mailbox_emu.cpp $(HDRS) $(CORE) ../cpu/cpu.h ../cpu/worker.h $(CPULIB)
	@mkdir -p $(B)
	$(CXX) $(CXXFLAGS) -I.. -I../include tests/mailbox_emu.cpp ../core/expert_home.cpp $(CPULIB) -lpthread -o $@

check-cuda: tests/mailbox_compile.cu $(HDRS)
	@mkdir -p $(B) $(CLANG_STUB) && touch $(CLANG_STUB)/curand_mtgp32_kernel.h
	@for a in sm_75 sm_86 sm_89 sm_90; do \
	  $(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-device-only --cuda-gpu-arch=$$a -isystem $(CLANG_STUB) -DTLM_NO_LAUNCH \
	    -std=c++17 -O2 -Wno-unknown-cuda-version -S tests/mailbox_compile.cu -o $(B)/mailbox_$$a.ptx || exit 1; done
	@for p in "sm_75 sm_75" "sm_86 sm_86" "sm_89 sm_89" "sm_90 sm_120"; do set -- $$p; \
	  $(CUDA128)/bin/ptxas -arch=$$2 -O3 -v $(B)/mailbox_$$1.ptx -o $(B)/mailbox_$$2.cubin 2> $(B)/mailbox_$$2.ptxas || { cat $(B)/mailbox_$$2.ptxas; exit 1; }; \
	  echo "check-cuda: mailbox $$2 ok ($$(grep -c 'Compiling entry' $(B)/mailbox_$$2.ptxas) kernels; $$(grep -o '[0-9]* bytes spill stores' $(B)/mailbox_$$2.ptxas | sort -u | tr '\n' ' '))"; done

check-host: tests/mailbox_compile.cu $(HDRS)
	@mkdir -p $(B) $(CLANG_STUB) && touch $(CLANG_STUB)/curand_mtgp32_kernel.h
	$(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-host-only -isystem $(CLANG_STUB) -std=c++17 -O2 -Wno-unknown-cuda-version \
	  -fsyntax-only tests/mailbox_compile.cu && echo "check-host: launch helpers ok"

check-hip: tests/mailbox_compile.cu $(HDRS) tests/hip_shim.h
	@mkdir -p $(B)
	@for a in gfx1100 gfx1101 gfx1102 gfx1200 gfx1201; do \
	  $(CLANG) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$$a -DTLM_HIP -DTLM_HIP_SHIM -I.. \
	    -std=c++17 -O2 -S tests/mailbox_compile.cu -o $(B)/mailbox_$$a.s || exit 1; \
	  echo "check-hip: mailbox $$a ok (realtime reads $$(grep -c MSG_RTN_GET_REALTIME $(B)/mailbox_$$a.s), scratch $$(grep -c 'scratch_store' $(B)/mailbox_$$a.s))"; done
