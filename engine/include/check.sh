#!/usr/bin/env bash
# Compile-checks the contract headers (each on its own, so none leans on another's includes) and runs the host-only
# smoke test. No GPU, no CUDA/ROCm toolkit, no ggml. Usage: engine/include/check.sh   (CXX=clang++ for clang)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
inc=(-I "$here" -I "$repo/engine")
cxx="${CXX:-g++}"
for h in "$here"/tlm/*.h; do
    echo "#include \"tlm/$(basename "$h")\"" | "$cxx" -std=c++17 -Wall -Wextra -Werror -fsyntax-only "${inc[@]}" -x c++ -
    echo "ok  $(basename "$h")"
done
# mailbox.h and relay.h are also C (the device side and the worker share them)
echo '#include "tlm/mailbox.h"' | gcc -std=c11 -Wall -Werror -fsyntax-only -I "$here" -x c -
echo "ok  mailbox.h as C"
echo '#include "tlm/relay.h"' | gcc -std=c11 -Wall -Werror -fsyntax-only -I "$here" -x c -
echo "ok  relay.h as C"
out="$(mktemp -d)"
"$cxx" -std=c++17 -Wall -Wextra -O1 "${inc[@]}" "$here/tests/contract_smoke.cpp" -o "$out/contract_smoke" -pthread
"$out/contract_smoke"
rm -rf "$out"
