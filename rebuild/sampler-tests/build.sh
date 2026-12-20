#!/bin/sh
# Builds and runs the sampler equivalence test, each source its own translation unit (as in the real build), at the
# Release flags CMake uses (-O3 -DNDEBUG) and at -O0. Usage: rebuild/sampler-tests/build.sh [cases]
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${TMPDIR:-/tmp}/tierlm-sampler-tests
mkdir -p "$out"
for opt in "-O3 -DNDEBUG" "-O0"; do
    tag=$(echo "$opt" | cut -c2-3)
    ${CXX:-g++} -std=c++17 $opt -I"$root/src" -o "$out/sampler_equiv_$tag" \
        "$here/sampler_equiv.cpp" "$here/old_server_sampler.cpp" "$here/old_speculate_accept.cpp" "$root/src/sampler.cpp"
    echo "== $opt"
    "$out/sampler_equiv_$tag" "${1:-4000}"
done
bash "$here/textdiff.sh"
