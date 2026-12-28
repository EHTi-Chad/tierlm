#!/bin/bash
# gemma4-acc.sh 26b|e4b IDS REF TAG [ENV=value ...]: Gemma 4 on the new engine word by word, against gemma4_ref.py's exact calculation.
# IDS and REF: files in C:/dev/referee/gemma4-data (REF in its 26b or e4b folder). Uses the graphics card.
D=C:/dev/referee/gemma4-data; M=$1; I=$2; R=$3; T=$4; shift 4
case $M in 26b) F=G:/Models/unsloth/Gemma-4-26B-A4B-it/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf;; e4b) F=G:/Models/unsloth/Gemma-4-E4B-it/gemma-4-E4B-it-Q4_K_M.gguf;; *) echo "26b or e4b"; exit 1;; esac
export TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0 TIERLM_CTX=8192 TIERLM_TIMING=1 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_STEP_TOP=300
for x in "$@"; do export "$x"; done
cd "$D/$M" || exit 1
rm -f "s-$T.txt"
C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe "$F" --step @$D/$I > "s-$T.txt" 2> "s-$T.err"; echo "$M $T: rc=$?, $(wc -l < "s-$T.txt") lines"
grep -iE 'engine|error|fail|spill|RAM|SSD|time' "s-$T.err" | cut -c1-260 | head -${LINES_MAX:-12}
python C:/dev/tierlm-rebuild/rebuild/referee/vs_ref.py "$R" "s-$T.txt"
