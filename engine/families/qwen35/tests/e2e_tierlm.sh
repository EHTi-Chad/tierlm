#!/bin/bash
# End to end through tierlm (tests/build_emu_tierlm.sh's binary: TIERLM_ENGINE=2 runs the qwen35 step on the host
# emulator) on make_tiny.py's four models: greedy output with guessing (scripted guesses wrong at different depths,
# prompt lookup, the model's own MTP block) must equal the output without, with no step falling back to ggml's graph
# except the ones that must (prompts longer than 16 tokens). Also printed: the plain output of ggml's path (the two
# round products' inputs to 8 bits differently, so they may part where two logits are within that rounding).
# usage: tests/e2e_tierlm.sh [N tokens]   (after make test, which writes build/tiny/*)
R=$(cd "$(dirname "$0")/../../../.." && pwd)
E=${EMU:-$R/build-q35/emu/tierlm-logits}
D=$(cd "$(dirname "$0")/.." && pwd)/build/tiny
N=${1:-24}; P="5 9 13"
export TIERLM_NO_REPACK=1 TIERLM_DEVICE=cpu
ok=1
for v in dense moe moe_fused next; do
  M=$D/$v/tiny.gguf
  plain=$(TIERLM_ENGINE=2 $E $M --gen $N $P 2>/tmp/q35e2e.err | tr '\n' ,)
  grep -q "ggml-free" /tmp/q35e2e.err || { echo "$v: the engine didn't run: $(grep engine /tmp/q35e2e.err | head -1)"; ok=0; continue; }
  ggml=$($E $M --gen $N $P 2>/dev/null | tr '\n' ,)
  same=0; a=(${plain//,/ }); b=(${ggml//,/ }); while [ $same -lt ${#a[@]} ] && [ "${a[$same]}" = "${b[$same]}" ]; do same=$((same+1)); done
  echo "$v: plain on the engine == ggml's plain for $same of ${#a[@]} tokens"
  runs=("TIERLM_DRAFT_N=3 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=3" "TIERLM_DRAFT_N=8 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=2"
        "TIERLM_DRAFT_N=15 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=6" "TIERLM_LOOKUP=8 TIERLM_NO_MTP=1" "TIERLM_DRAFT_N=3")
  for r in "${runs[@]}"; do
    out=$(env $r TIERLM_ENGINE=2 $E $M --gen-spec $N $P 2>/tmp/q35e2e.err | tr '\n' ,)
    fb=$(grep -c "went to ggml's graph" /tmp/q35e2e.err)
    st=$(grep "^steps " /tmp/q35e2e.err | head -1)
    res=ok; [ "$out" = "$plain" ] || { res=FAIL; ok=0; }
    echo "  $v $(echo "$r" | sed 's/TIERLM_DRAFT_SCRIPT=[^ ]* //'): guessed == plain: $([ $res = ok ] && echo yes || echo NO), kinds of fallback to ggml $fb ($st) -> $res"
    [ $fb -gt 0 ] && grep "went to ggml's graph" /tmp/q35e2e.err | sed 's/^/      /'
  done
done
[ $ok = 1 ] && echo "e2e: all ok" || echo "e2e: FAILED"
