#!/bin/bash
# tierlm-logits with TIERLM_ENGINE=2 running the qwen4exp step on the host emulator (tests only): the default CPU build's
# objects (BUILD, default build-rb) with model_engine.cpp rebuilt for TIERLM_Q4X_ENGINE + TIERLM_Q4X_EMU and the engine
# compiled as C++ with TLM_HOST_EMU, relinked into OUT (default build-emu). Tiny models only: every kernel runs lane by
# lane on the CPU.
set -e
R=$(cd "$(dirname "$0")/../../../.." && pwd)
B=${BUILD:-$R/build-rb}; O=${OUT:-$R/build-emu}
mkdir -p "$O"
INC="-I$R/src -I$R/third_party/json -I$R/third_party/ggml/include -I$R/engine -I$R/engine/include"
g++ -std=gnu++17 -O2 -DNDEBUG -DGGML_USE_CPU -DTIERLM_Q4X_ENGINE=1 -DTIERLM_Q4X_EMU=1 $INC -c "$R/src/model_engine.cpp" -o "$O/model_engine.o"
g++ -std=gnu++17 -O2 -DNDEBUG -DTLM_HOST_EMU -ffp-contract=off -fno-strict-aliasing -I$R/engine -I$R/engine/include -w -x c++ \
    -c "$R/engine/families/qwen4exp/q4x_engine.cu" -o "$O/q4x_engine.o"
make -s -C "$R/engine/cpu" build/libtlm_cpu.a          # (the RAM experts' CPU worker)
cp "$B/libtierlm_core.a" "$O/libtierlm_core.a"
ar d "$O/libtierlm_core.a" model_engine.cpp.o
ar r "$O/libtierlm_core.a" "$O/model_engine.o" "$O/q4x_engine.o"
c++ -O3 "$B/CMakeFiles/tierlm-logits.dir/tools/logits.cpp.o" -o "$O/tierlm-logits" "$O/libtierlm_core.a" "$R/engine/cpu/build/libtlm_cpu.a" \
    "$B/third_party/ggml/src/libggml.a" -ldl "$B/third_party/ggml/src/libggml-cpu.a" "$B/third_party/ggml/src/libggml-base.a" -lm \
    /usr/lib/gcc/x86_64-linux-gnu/13/libgomp.so /usr/lib/x86_64-linux-gnu/libpthread.a
# (card sampling end to end, tests/sample_e2e.cpp: MODEL none|lookup|mtp|dflash REPLIES TOKENS [seed] [set])
g++ -std=gnu++17 -O2 $INC -w "$R/engine/families/qwen4exp/tests/sample_e2e.cpp" -o "$O/sample_e2e" "$O/libtierlm_core.a" "$R/engine/cpu/build/libtlm_cpu.a" \
    "$B/third_party/ggml/src/libggml.a" -ldl "$B/third_party/ggml/src/libggml-cpu.a" "$B/third_party/ggml/src/libggml-base.a" -lm -lgomp -lpthread
echo "built $O/tierlm-logits (TIERLM_ENGINE=2: the qwen4exp step on the host emulator)"
