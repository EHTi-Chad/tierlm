#!/usr/bin/env bash
# Tests of the ggml-free GGUF reader (engine/core/gguf*) and tools/gguf_diff. Linux; CPU only.
#
#   engine/core/tests/run_tests.sh [--full]
# env: PY       python with gguf (gguf-py 0.19+), numpy, torch, transformers, tokenizers, pillow  (default python3)
#      BUILD    build folder (default /tmp/tlm-core-build); WORK scratch folder (default /tmp/tlm-core-work)
#      TLM_GGML_DIR  a checkout of the ggml fork: also compares against ggml's reader (gguf_diff --ggml)
#      JOBS     build jobs (default 2)
# --full: the corruption sweep (every cut, every byte changed) on every file, ASan+UBSan (minutes); default: the
#         edge-case files and three tiny models.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CORE="$(dirname "$HERE")"
ROOT="$(cd "$CORE/../.." && pwd)"
PY="${PY:-python3}"
BUILD="${BUILD:-/tmp/tlm-core-build}"
WORK="${WORK:-/tmp/tlm-core-work}"
JOBS="${JOBS:-2}"
FULL=0; [ "${1:-}" = "--full" ] && FULL=1
fail=0
step() { echo; echo "== $*"; }

step "build (plain and ASan+UBSan)"
cmake -S "$CORE" -B "$BUILD/plain" -G Ninja ${TLM_GGML_DIR:+-DTLM_GGML_DIR="$TLM_GGML_DIR"} >/dev/null
cmake --build "$BUILD/plain" -j"$JOBS"
cmake -S "$CORE" -B "$BUILD/asan" -G Ninja -DTLM_SANITIZE=ON >/dev/null
cmake --build "$BUILD/asan" -j"$JOBS" --target gguf_diff gguf_api_test gguf_corrupt_test

step "files: edge cases and the tiny models"
rm -rf "$WORK/edge" "$WORK/tiny" "$WORK/bad"
"$PY" -I "$HERE/make_edge_cases.py" "$WORK/edge"
"$PY" -I "$HERE/collect_tiny.py" "$ROOT" "$WORK/tiny"

step "engine reader vs gguf-py"
"$PY" -I "$HERE/compare_all.py" "$BUILD/asan/gguf_diff" "$WORK/tiny" "$WORK/edge" | grep -v '^SAME' || fail=1
if [ -n "${TLM_GGML_DIR:-}" ]; then
  step "engine reader vs ggml"
  "$PY" -I "$HERE/compare_all.py" --ggml "$BUILD/plain/gguf_diff_ggml" "$BUILD/plain/gguf_diff" "$WORK/tiny" \
    "$WORK/edge" | grep -v '^SAME' || fail=1
fi

step "contract getters and mapped bytes"
"$BUILD/asan/gguf_api_test" "$WORK/edge" || fail=1

step "broken files, one by one"
"$PY" -I "$HERE/corrupt_cases.py" "$BUILD/asan/gguf_diff" "$WORK/bad" \
  ${TLM_GGML_DIR:+"$BUILD/plain/gguf_diff_ggml"} | grep -v '^ok' || fail=1

step "corruption sweep"
if [ $FULL = 1 ]; then files=("$WORK"/edge/*.gguf "$WORK"/tiny/*.gguf)
else files=("$WORK"/edge/*.gguf "$WORK"/tiny/tiny_models.llama.*.gguf "$WORK"/tiny/tiny_models.extra.001.*-00002-of-*.gguf \
            "$WORK"/tiny/tiny_deepseek4.*.gguf)
fi
"$BUILD/asan/gguf_corrupt_test" "${files[@]}" | tail -n 4 || fail=1

echo
[ $fail = 0 ] && echo "ALL PASSED" || echo "SOME TESTS FAILED"
exit $fail
