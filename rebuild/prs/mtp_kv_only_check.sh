#!/bin/bash
# MTP catch-up kv-only vs full layer on the emulator: output, steps line, MTP cache hashes
# usage: rebuild/prs/mtp_kv_only_check.sh path/to/tiny_mtp.gguf (engine/families/qwen4exp: make_tiny.py --mtp)
R=$(cd "$(dirname "$0")/../.." && pwd); E=${EMU:-$R/build-emu/tierlm-logits}; M=$1; P="5 17 42 99 3 250 7 1 12 88"; N=24
plain=$(TIERLM_ENGINE=2 $E $M --gen $N $P 2>/dev/null | tr '\n' ,)
echo "plain: $plain"
for r in "TIERLM_DRAFT_N=3" "TIERLM_DRAFT_N=4 TIERLM_DRAFT_ADAPT=0 TIERLM_Q4X_ACCEPT=1" "TIERLM_DRAFT_N=3 TIERLM_Q4X_MTP_FOLD=0"; do
  for kv in 1 0; do
    out=$(env $r TIERLM_Q4X_MTP_KV_ONLY=$kv Q4X_MTP_KV_HASH=1 TIERLM_ENGINE=2 $E $M --gen-spec $N $P 2>${TMPDIR:-/tmp}/err_$kv | tr '\n' ,)
    grep '^mtp kv:' ${TMPDIR:-/tmp}/err_$kv > ${TMPDIR:-/tmp}/h_$kv
    echo "[$r KV_ONLY=$kv] same as plain: $([ "$out" = "$plain" ] && echo yes || echo NO); fallbacks $(grep -c 'went to ggml' ${TMPDIR:-/tmp}/err_$kv); $(grep '^steps' ${TMPDIR:-/tmp}/err_$kv); hashes $(wc -l < ${TMPDIR:-/tmp}/h_$kv)"
  done
  cmp -s ${TMPDIR:-/tmp}/h_1 ${TMPDIR:-/tmp}/h_0 && echo "  MTP cache hashes identical" || { echo "  MTP cache hashes DIFFER"; diff ${TMPDIR:-/tmp}/h_1 ${TMPDIR:-/tmp}/h_0 | head -4; }
done
