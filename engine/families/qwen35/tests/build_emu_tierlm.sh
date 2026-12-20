#!/bin/bash
# tierlm-logits with TIERLM_ENGINE=2 running the qwen35 step on the host emulator (tests only): a default CPU build's
# objects (BUILD, default build-q35) with src/model_engine.cpp + q35_hook.patch (applied to a copy of src/, the tree is
# not touched) rebuilt for TIERLM_Q35_ENGINE + TIERLM_Q35_EMU and the engine compiled as C++ with TLM_HOST_EMU, relinked
# into OUT (default BUILD/emu). Tiny models only: every kernel runs lane by lane on the CPU.
set -e
R=$(cd "$(dirname "$0")/../../../.." && pwd)
B=${BUILD:-$R/build-q35}; O=${OUT:-$B/emu}
mkdir -p "$O"
T=$(mktemp -d)
cp -r "$R/src" "$T/src"
(cd "$T" && patch -s -p1 < "$R/engine/families/qwen35/q35_hook.patch")
INC="-I$T/src -I$R/third_party/json -I$R/third_party/ggml/include -I$R/engine -I$R/engine/include"
g++ -std=gnu++17 -O2 -DNDEBUG -DGGML_USE_CPU -DTIERLM_Q35_ENGINE=1 -DTIERLM_Q35_EMU=1 $INC -c "$T/src/model_engine.cpp" -o "$O/model_engine.o"
g++ -std=gnu++17 -O2 -DNDEBUG -DTLM_HOST_EMU -ffp-contract=off -fno-strict-aliasing -I$R/engine -I$R/engine/include -w -x c++ \
    -c "$R/engine/families/qwen35/q35_engine.cu" -o "$O/q35_engine.o"
rm -rf "$T"
cp "$B/libtierlm_core.a" "$O/libtierlm_core.a"
ar d "$O/libtierlm_core.a" model_engine.cpp.o
ar r "$O/libtierlm_core.a" "$O/model_engine.o" "$O/q35_engine.o"
c++ -O3 "$B/CMakeFiles/tierlm-logits.dir/tools/logits.cpp.o" -o "$O/tierlm-logits" "$O/libtierlm_core.a" \
    "$B/third_party/ggml/src/libggml.a" -ldl "$B/third_party/ggml/src/libggml-cpu.a" "$B/third_party/ggml/src/libggml-base.a" -lm \
    -fopenmp -lpthread
echo "built $O/tierlm-logits (TIERLM_ENGINE=2: the qwen35 step on the host emulator)"
