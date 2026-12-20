#!/bin/bash
# End to end through tierlm (tests/build_emu_tierlm.sh's binary: TIERLM_ENGINE=2 runs the qwen4exp step on the host
# emulator): greedy output with guessing (scripted guesses wrong at different depths, prompt lookup, the MTP block on the
# engine or on ggml's graph, the accept on the card or on the host) must
# be identical to greedy output without, on the engine, and no step may fall back to ggml's graph. Against today's ggml
# path (GGML, default build) the output is compared too: the two round products' inputs to 8 bits differently (logits
# ~1e-2 apart), so they agree up to the first near-tie; where they part, the top-2 gap there is printed.
# usage: e2e_tierlm.sh DIR (make_tiny.py's output, with tiny_mtp.gguf from make_tiny.py --mtp, and DIR/dfl, DIR/dfl16
# from make_tiny_dflash.py: random DFlash 2 drafters, and tiny_q8x.gguf from make_tiny.py --q8x: every layer's experts
# split between VRAM slots and the CPU worker, TIERLM_Q4X_RAMX_TEST; exact experts, so its replies are the all-on-card
# engine's to the bit; then, windows 64 and 16; the drafter on the engine, its walks checked
# against the host's walk, or on its ggml graphs)
D=${1:-build/tiny}
R=$(cd "$(dirname "$0")/../../../.." && pwd)
E=${EMU:-$R/build-emu/tierlm-logits}; G=${GGML:-$R/build-rb/tierlm-logits}
P="5 17 42 99 3 250 7 1 12 88"; N=24; ok=1
for M in $D/tiny.gguf $D/tiny_mtp.gguf $D/tiny_q8x.gguf; do
  plain=$(TIERLM_ENGINE=2 $E $M --gen $N $P 2>/dev/null | tr '\n' ,)
  runs=("TIERLM_DRAFT_N=3 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=3" "TIERLM_DRAFT_N=8 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=2"
        "TIERLM_DRAFT_N=15 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=6" "TIERLM_LOOKUP=8 TIERLM_NO_MTP=1"
        "TIERLM_Q4X_ACCEPT=1 TIERLM_DRAFT_N=3 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=3"
        "TIERLM_Q4X_ACCEPT=1 TIERLM_DRAFT_N=15 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=6")
  case $M in *q8x*) runs=("TIERLM_Q4X_RAMX_TEST=2" "TIERLM_Q4X_RAMX_TEST=3 TIERLM_DRAFT_N=8 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=2"
                           "TIERLM_Q4X_RAMX_TEST=2 TIERLM_Q4X_ACCEPT=1 TIERLM_DRAFT_N=15 TIERLM_DRAFT_SCRIPT=${plain%,} TIERLM_DRAFT_CORRUPT=6");; esac
  case $M in *tiny.gguf) runs+=("TIERLM_DFLASH=$D/dfl TIERLM_Q4X_DFLASH_CHECK=1" "TIERLM_DFLASH=$D/dfl TIERLM_Q4X_ACCEPT=1"
                                "TIERLM_DFLASH=$D/dfl TIERLM_Q4X_DRAFT_VOCAB=160" "TIERLM_DFLASH=$D/dfl16 TIERLM_Q4X_DFLASH_CHECK=1"
                                "TIERLM_DFLASH=$D/dfl TIERLM_Q4X_DFLASH=0");; esac
  case $M in *mtp*) runs+=("TIERLM_DRAFT_N=3" "TIERLM_DRAFT_N=3 TIERLM_Q4X_ACCEPT=1" "TIERLM_DRAFT_N=3 TIERLM_Q4X_MTP=0"
                           "TIERLM_DRAFT_N=4 TIERLM_DRAFT_ADAPT=0 TIERLM_Q4X_CHAIN=0" "TIERLM_DRAFT_N=4 TIERLM_DRAFT_ADAPT=0 TIERLM_Q4X_ACCEPT=1"
                           "TIERLM_DRAFT_N=4 TIERLM_DRAFT_ADAPT=0 TIERLM_Q4X_ACCEPT=1 TIERLM_Q4X_DRAFT_VOCAB=160 TIERLM_Q4X_DRAFT_VOCAB_CHECK=1");; esac
  for r in "${runs[@]}"; do
    out=$(env $r TIERLM_ENGINE=2 $E $M --gen-spec $N $P 2>/tmp/e2e.err | tr '\n' ,)
    fb=$(grep -c "went to ggml" /tmp/e2e.err); st=$(grep '^steps' /tmp/e2e.err)
    [ "$out" = "$plain" ] && [ "$fb" = 0 ] && res=ok || { res=FAIL; ok=0; }
    dv=$(grep 'draft vocabulary' /tmp/e2e.err | sed 's/draft vocabulary: //')
    if [ -n "$dv" ]; then set -- $(echo "$dv" | grep -o '[0-9]*' | head -2); [ "$1" = "$2" ] || { res=FAIL; ok=0; }; dv=" [draft vocabulary: $dv]"; fi
    dw=$(grep 'DFlash on the engine' /tmp/e2e.err | sed 's/DFlash on the engine: //')
    if [ -n "$dw" ]; then set -- $(echo "$dw" | grep -o '[0-9]*' | head -2); [ "$1" = "$2" ] || { res=FAIL; ok=0; }; dv="$dv [$dw]"; fi
    case "$r" in *RAMX_TEST*) rw=$(grep -o 'experts in RAM: [0-9]* windows' /tmp/e2e.err | grep -o '[0-9]*'); [ "${rw:-0}" -gt 0 ] || { res=FAIL; ok=0; }; dv="$dv [$rw windows to the CPU worker]";; esac
    case "$r" in *TIERLM_Q4X_DFLASH=0*) ;; *TIERLM_DFLASH*) grep -q "the DFlash drafter too" /tmp/e2e.err || { res=FAIL; ok=0; dv="$dv [drafter not on the engine]"; };; esac
    echo "$(basename $M) $(echo "$r" | sed "s/TIERLM_DRAFT_SCRIPT=[^ ]* //;s#$D/##g"): guessed == plain, $fb fallbacks ($st)$dv -> $res"
  done
  ggml=$($G $M --gen $N $P 2>/dev/null | tr '\n' ,)
  python3 - "$plain" "$ggml" "$M" "$G" "$P" <<'PY'
import sys, subprocess, numpy as np
e, g = [list(map(int, x.strip(',').split(','))) for x in sys.argv[1:3]]
n = next((i for i in range(len(e)) if e[i] != g[i]), len(e))
msg = f"{sys.argv[3].split('/')[-1]}: engine and ggml greedy agree for {n} of {len(e)} tokens"
if n < len(e):
    ids = sys.argv[5].split() + list(map(str, g[:n]))
    v = np.array(list(map(float, subprocess.run([sys.argv[4], sys.argv[3], *ids], capture_output=True, text=True).stdout.split())))
    o = np.argsort(-v)
    msg += f"; at token {n} ggml's top two are {(v[o[0]] - v[o[1]]) / abs(v).max():.1%} of the logit scale apart (a near-tie)"
print(msg)
PY
done
[ $ok = 1 ] && echo "e2e: all ok" || { echo "e2e: FAILED"; exit 1; }
