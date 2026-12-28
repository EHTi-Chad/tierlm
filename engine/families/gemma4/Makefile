# engine/families/gemma4: tests and compile checks of the gemma4 family, standalone (the main build isn't involved).
#
#   make test          make_tiny.py writes two tiny Gemma 4 models (e4b: per-layer inputs, shared caches, double-wide MLP,
#                      final softcap; moe: experts beside the MLP, keys as values, 512-wide full heads) and their numpy
#                      references (with LOGITS=<tierlm-logits>: the numpy model checked against tierlm's ggml CPU path
#                      first); emu_test runs the family's real kernels on the host emulator (engine/kernels/kemu.h) for
#                      each; make_tiny.py --forced checks every point against the engine-shaped reference with the
#                      engine's stream and caches fed in
#   make check-cuda    kernels -> PTX with clang (CUDA mode) -> SASS with CUDA 12.8's ptxas (sm_75, sm_86, sm_89, sm_120)
#   make check-host    g4_engine.cu's host side (launches, graphs, PDL) against the CUDA 12.8 runtime headers
#   make check-hip     kernels for gfx1100, gfx1101, gfx1102, gfx1200, gfx1201 with clang -x hip and the HIP shim
#   make graph-lines   check G: the graph lines of two emulator runs must be equal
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
VARIANTS  ?= e4b moe
EMUFLAGS  := -std=c++17 -O2 -DTLM_HOST_EMU -ffp-contract=off -fno-strict-aliasing -I$(ENG) -I$(ENG)/include -I$(ENG)/../src -Wall -Wno-unknown-pragmas -Wno-unused-function
FAMFLAGS  := -std=c++17 -O2 -I$(ENG) -I$(ENG)/include -I$(ENG)/../src -Wall -Wextra
SRC       := g4.h g4_kernels.cuh g4_engine.cu $(wildcard ../../kernels/*.cuh ../../kernels/*.h)
CORE_SRC  := $(CORE)/gguf.cpp $(CORE)/gguf_types.cpp $(ENG)/../src/platform/file_map_posix.cpp $(CORE)/tensor_table.cpp $(CORE)/registry.cpp

.PHONY: test check-cuda check-host check-hip graph-lines clean

test: $(B)/emu_test $(B)/tiny/e4b/scenario.txt
	@for v in $(VARIANTS); do echo "== $$v"; \
	  G4_DUMP=$(B)/got_$$v.bin G4_DUMP_STATE=$(B)/state_$$v.bin $(B)/emu_test $(B)/tiny/$$v || exit 1; \
	  $(PY) -I tests/make_tiny.py --forced $(B)/tiny/$$v $(B)/got_$$v.bin $(B)/state_$$v.bin || exit 1; done

$(B)/tiny/e4b/scenario.txt: tests/make_tiny.py
	@mkdir -p $(B)
	$(PY) -I tests/make_tiny.py $(B)/tiny $(LOGITS)

$(B)/g4_engine_emu.o: $(SRC)
	@mkdir -p $(B)
	$(CXX) $(EMUFLAGS) -x c++ -c g4_engine.cu -o $@
$(B)/family.o: family.cpp g4.h
	@mkdir -p $(B)
	$(CXX) $(FAMFLAGS) -c family.cpp -o $@
$(B)/core_emu.a: $(CORE_SRC)
	@mkdir -p $(B)/core
	for f in $(CORE_SRC); do $(CXX) -std=c++17 -O1 -I$(ENG) -I$(ENG)/include -I$(ENG)/../src -c $$f -o $(B)/core/$$(basename $$f .cpp).o || exit 1; done
	ar rcs $@ $(B)/core/*.o
$(B)/emu_test: tests/emu_test.cpp $(B)/g4_engine_emu.o $(B)/family.o $(B)/core_emu.a
	$(CXX) $(FAMFLAGS) tests/emu_test.cpp $(B)/g4_engine_emu.o $(B)/family.o $(B)/core_emu.a -o $@

graph-lines: $(B)/emu_test $(B)/tiny/e4b/scenario.txt
	TIERLM_GRAPH_HASH=1 $(B)/emu_test $(B)/tiny/moe 2>&1 | grep '^graph:' | sort > $(B)/g1.txt
	TIERLM_GRAPH_HASH=1 $(B)/emu_test $(B)/tiny/moe 2>&1 | grep '^graph:' | sort > $(B)/g2.txt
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
	  echo "check-cuda: $$2 ok ($$(grep -c '^.visible .entry\|^.entry' $(B)/cc_$$1.ptx) kernels)"; done

check-host: $(SRC)
	@mkdir -p $(B)
	$(CLANG) -x cuda --cuda-path=$(CUDA128) --cuda-host-only --cuda-gpu-arch=sm_86 -isystem $(CLANG_STUB) -I$(ENG) -I$(ENG)/include \
	  -std=c++17 -O1 -Wno-unknown-cuda-version -c g4_engine.cu -o $(B)/g4_engine_sm86.o
	@echo "check-host: g4_engine.cu host side against the CUDA 12.8 runtime headers ok"

HIP_ARCHS := gfx1100 gfx1101 gfx1102 gfx1200 gfx1201
check-hip: tests/compile_check.cu $(SRC)
	@mkdir -p $(B)
	@for a in $(HIP_ARCHS); do \
	  $(CLANG) -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$$a -DTLM_HIP -DTLM_HIP_SHIM -I$(ENG) \
	    -include ../../kernels/tests/hip_shim.h -std=c++17 -O2 -S tests/compile_check.cu -o $(B)/cc_$$a.s || exit 1; \
	  echo "check-hip: $$a ok (kernels $$(grep -c '^\s*\.amdhsa_kernel' $(B)/cc_$$a.s))"; done

clean:
	rm -rf $(B)
