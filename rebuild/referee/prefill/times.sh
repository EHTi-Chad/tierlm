#!/bin/bash
# times.sh TAG "N1,N2,..." [ENV=value]: Qwen4 NVFP4's prompt speed at many lengths in one load (median of 6 after a first; all runs in t-TAG.err). Uses the card.
T=$1; L=$2; shift 2; cd /c/dev/referee/prompt-data; export TIERLM_Q4X_HC_READ=1 TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0 TIERLM_CTX=131072 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_Q4X_SHORT=0
for x in "$@"; do export "$x"; done
TIERLM_PROMPT_LENS=$L TIERLM_PROMPT_REPEAT=6 C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe ${M:-G:/Models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf} @C:/dev/referee/prompt-data/p2000.ids > t-$T.txt 2> t-$T.err
grep -iE "error|refused" t-$T.err | head -3
echo "$T:$(for n in ${L//,/ }; do echo -n "  $n: $(grep "again $n tokens" t-$T.err | sed 's/.*s, \([0-9]*\) tok.*/\1/' | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}')"; done)"
