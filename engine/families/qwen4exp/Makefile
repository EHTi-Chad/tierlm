# engine/families/qwen4exp: tests and compile checks of the qwen4exp family, standalone (the main build isn't involved).
#
#   make test          host-emulated parity: make_tiny.py writes the tiny model and its numpy references (and checks the
#                      numpy model against tierlm's ggml path when LOGITS= points at a tierlm-logits), then emu_test
#                      runs the family's real kernels on the SIMT emulator (tests/simt_emu.h)
#   make check-cuda    kernels -> PTX with clang (CUDA mode) -> SASS with CUDA 12.8's ptxas: sm_75, sm_86, sm_89, and
#                      sm_120 (from sm_90 PTX: clang 18 has no sm_120), as engine/kernels' check-cuda
#   make check-host    the engine's host side with clang in CUDA mode (launches, graphs, PDL attributes against the CUDA
#                      runtime headers)
#   make check-hip     kernels for gfx1100, gfx1101, gfx1102, gfx1200, gfx1201 with clang -x hip and the HIP shim
#   make graph-lines   check G: the graph lines of two emulator runs must be equal
#   make dfl-test      the DFlash drafter alone on the emulator (tests/dfl_test.cpp) with F32, BF16 and Q8_0 weights,
#                      each checked by tests/dflash_ref.py --a8 (its products' inputs in 8 bits, as the engine's)
#   make hcread-test   the one-launch mixer read alone (tests/hcread_emu.cpp, about 2 minutes): widths, blocks running at
#                      once on real threads, poisoned shared memory, a double-precision reference
# Lean on purpose (2-core box): one translation unit at a time, no parallel jobs.

PY        ?= python3
CXX       ?= g++
CLANG     ?= clang++-18
CUDA128   ?= /tmp/w2c/cuda128
CLANG_STUB ?= /tmp/w2c/stub
LOGITS    ?=
B         ?= build
ENG       := ../..
CORE      := $(ENG)/core
EMUFLAGS  := -std=c++17 -O2 -DTLM_HOST_EMU -ffp-contract=off -fno-strict-aliasing -I$(ENG) -I$(ENG)/include -Wall -Wno-unknown-pragmas -Wno-unused-function
FAMFLAGS  := -std=c++17 -O2 -I$(ENG) -I$(ENG)/include -Wall -Wextra
SRC       := q4x.h q4x_kernels.cuh q4x_dflash.cuh q4x_hcfused.cuh q4x_hcread.cuh q4x_engine.cu family.cpp $(wildcard ../../kernels/*.cuh ../../kernels/*.h)
CORE_SRC  := $(CORE)/gguf.cpp $(CORE)/gguf_types.cpp $(CORE)/tensor_table.cpp $(ENG)/../src/platform/file_map_posix.cpp $(CORE)/registry.cpp

.PHONY: test dfl-test hcread-test check-cuda check-host check-hip graph-lines clean

CPULIB    := $(ENG)/cpu/build/libtlm_cpu.a

test: $(B)/emu_test $(B)/tiny/scenario.txt $(B)/tiny/tiny_q8x.gguf
	Q4X_DUMP=$(B)/got.bin Q4X_DUMP_STATE=$(B)/state.bin $(B)/emu_test $(B)/tiny
	$(PY) -I tests/make_tiny.py --forced $(B)/tiny $(B)/got.bin $(B)/state.bin

$(B)/tiny/scenario.txt: tests/make_tiny.py
	@mkdir -p $(B)
	$(PY) -I tests/make_tiny.py $(B)/tiny $(LOGITS)

$(B)/tiny/tiny_q8x.gguf: tests/make_tiny.py
	@mkdir -p $(B)/tiny
	$(PY) -I tests/make_tiny.py --q8x $@

$(CPULIB): FORCE
	$(MAKE) -C $(ENG)/cpu build/libtlm_cpu.a
FORCE:

$(B)/q4x_engine_emu.o: $(SRC)
	@mkdir -p $(B)
	$(CXX) $(EMUFLAGS) -x c++ -c q4x_engine.cu -o $@
$(B)/family_emu.o: family.cpp q4x.h
	@mkdir -p $(B)
	$(CXX) $(FAMFLAGS) -c family.cpp -o $@
$(B)/core_emu.a: $(CORE_SRC)
	@mkdir -p $(B)/core
	for f in $(CORE_SRC); do $(CXX) -std=c++17 -O1 -I$(ENG) -I$(ENG)/include -I$(ENG)/../src -c $$f -o $(B)/core/$$(basename $$f .cpp).o || exit 1; done
	ar rcs $@ $(B)/core/*.o
$(B)/emu_test: tests/emu_test.cpp $(B)/q4x_engine_emu.o $(B)/family_emu.o $(B)/core_emu.a ../../../src/sampler.cpp $(CPULIB)
	$(CXX) $(FAMFLAGS) -I../../../src tests/emu_test.cpp ../../../src/sampler.cpp $(B)/q4x_engine_emu.o $(B)/family_emu.o $(B)/core_emu.a $(CPULIB) -lpthread -o $@

$(B)/dfl_test: tests/dfl_test.cpp $(B)/q4x_engine_emu.o
	$(CXX) $(FAMFLAGS) tests/dfl_test.cpp $(B)/q4x_engine_emu.o -o $@
dfl-test: $(B)/dfl_test
	@for w in f32 bf16 q8; do $(B)/dfl_test $(B)/dfl_$$w.bin $$w || exit 1; \
	  echo "exact activations (8-bit rounding's cost, for the record):"; $(PY) -I ../../../tests/dflash_ref.py $(B)/dfl_$$w.bin; \
	  echo "8-bit activations, as the engine computes:"; $(PY) -I ../../../tests/dflash_ref.py $(B)/dfl_$$w.bin --a8 || exit 1; done

$(B)/hcread_emu: tests/hcread_emu.cpp q4x_hcread.cuh $(wildcard ../../kernels/*.cuh ../../kernels/*.h)
	@mkdir -p $(B)
	$(CXX) $(filter-out -DTLM_HOST_EMU,$(EMUFLAGS)) tests/hcread_emu.cpp -lpthread -o $@
hcread-test: $(B)/hcread_emu
	$(B)/hcread_emu

graph-lines: $(B)/emu_test $(B)/tiny/scenario.txt
	Q4X_ONLY_B=1 TIERLM_GRAPH_HASH=1 $(B)/emu_test $(B)/tiny 2>&1 | grep '^graph:' | sort > $(B)/g1.txt
	Q4X_ONLY_B=1 TIERLM_GRAPH_HASH=1 $(B)/emu_test $(B)/tiny 2>&1 | grep '^graph:' | sort > $(B)/g2.txt
	@cat $(B)/g1.txt
	cmp $(B)/g1.txt $(B)/g2.txt && echo "graph-lines: two runs give the same lines"

CUDA_ARCHS := sm_75 sm_86 sm_89 sm_90
check-cuda: tests/compile_check.cu $(SRC)
	@mkdir -p $(B)
	@for a in $(CUDA_ARCHS); do \
	  $(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-device-only --cuda-gpu-arch=$$a -isystem $(CLANG_STUB) -DTLM_NO_LAUNCH \
	    -std=c++17 -O2 -Wno-unknown-cuda-version -S tests/compile_check.cu -o $(B)/cc_$$a.ptx || exit 1; done
	@for p in "sm_75 sm_75" "sm_86 sm_86" "sm_89 sm_89" "sm_90 sm_120"; do set -- $$p; \
	  $(CUDA128)/bin/ptxas -arch=$$2 -O3 $(B)/cc_$$1.ptx -o $(B)/cc_$$2.cubin || exit 1; \
	  echo "check-cuda: $$2 ok ($$(grep -c '^.visible .entry\|^.entry' $(B)/cc_$$1.ptx) kernels, ptxas $$($(CUDA128)/bin/ptxas --version | sed -n 's/.*release \([0-9.]*\).*/\1/p'))"; done

check-host: $(SRC)
	@mkdir -p $(B)
	$(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-host-only --cuda-gpu-arch=sm_86 -isystem $(CLANG_STUB) -I$(ENG) -I$(ENG)/include \
	  -std=c++17 -O1 -Wno-unknown-cuda-version -c q4x_engine.cu -o $(B)/q4x_engine_sm86.o
	@echo "check-host: q4x_engine.cu host side against the CUDA 12.8 runtime headers ok (device side: check-cuda)"

HIP_ARCHS := gfx1010 gfx1012 gfx1030 gfx1031 gfx1032 gfx1034 gfx1100 gfx1101 gfx1102 gfx1200 gfx1201
check-hip: tests/compile_check.cu tests/hip_extra.h $(SRC)
	@mkdir -p $(B)
	@for a in $(HIP_ARCHS); do \
	  $(CLANG) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$$a -DTLM_HIP -DTLM_HIP_SHIM -DQ4X_HIP_EXTRA -I$(ENG) \
	    -include tests/hip_extra.h -std=c++17 -O2 -S tests/compile_check.cu -o $(B)/cc_$$a.s || exit 1; \
	  echo "check-hip: $$a ok (dot4 $$(grep -c v_dot4_i32_iu8 $(B)/cc_$$a.s), kernels $$(grep -c '^\s*\.amdhsa_kernel' $(B)/cc_$$a.s))"; done

clean:
	rm -rf $(B)
