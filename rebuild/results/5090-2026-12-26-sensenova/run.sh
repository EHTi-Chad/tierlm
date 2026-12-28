#!/bin/bash
# run.sh step|lens NAME IDS EXACT [VAR=value ...]: the engine word by word, or whole prompts of LENS lengths, against the saved exact answer. MODEL, BIN, CTX, NOTE
cd /c/dev/referee/sn || exit 1; K=$1; N=$2; I=$3; X=$4; shift 4; M=${MODEL:-G:/Models/SenseNova/SenseNova-Loop-9B/SenseNova-Loop-9B-Q8_0.gguf}; S=$(date +%s)
[ $K = lens ] && P="TIERLM_PROMPT_LENS=${LENS:-17,33,48,64,65,100,127,128,200,255,256,257,300,333,384,400,450,500,512,513,550}" || P=A=1
env TIERLM_CTX=${CTX:-8192} TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/sn/${NOTE:-note-$N} TIERLM_MTP=0 $P "$@" timeout ${T:-280} ${BIN:-/c/dev/tierlm-rebuild/build-dev}/tierlm-logits.exe $M $([ $K = step ] && echo --step) @$I > $N.txt 2> $N.err
echo "$N rc=$? $(( $(date +%s) - S )) s, $(wc -l < $N.txt) lines"; grep -iE "error|fail|can't|loaded|feed-forward|at a time|refus|\[prefill\]" $N.err | cut -c1-${W:-260} | tail -${L:-6}
EXACT=$X ./plain_ref.exe $M $I $N.txt | tail -1
