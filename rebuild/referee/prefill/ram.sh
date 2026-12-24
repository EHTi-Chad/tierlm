#!/bin/bash
# ram.sh TAG [ENV=value ...]: Qwen4 NVFP4 with experts in RAM (the card limited to 15.3 GB), prompt speed at N=500,1000,2000, all in one load. Uses the card,
# one at a time. ggml's reader: no TIERLM_Q4X_PREFILL. Each reader keeps its own note of the room it needs (NOTE), so only its first run loads twice.
T=$1; shift; D=C:/dev/referee/prompt-data; cd $D
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 4000 ] || { echo "the card is in use: not run"; exit 1; }
export TIERLM_Q4X_HC_READ=1 TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0 TIERLM_CTX=131072 TIERLM_TIMING=1 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_Q4X_SHORT=0
export TIERLM_VRAM_MB=15300 TIERLM_SPLIT=experts TIERLM_HOT=live TIERLM_VRAM_NOTE=$D/${NOTE:-note-ram}.txt
for x in "$@"; do export "$x"; done
TIERLM_PROMPT_LENS=${N:-500,1000,2000} TIERLM_PROMPT_REPEAT=${R:-4} C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe G:/Models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf @$D/p2000.ids > r-$T.txt 2> r-$T.err; echo "$T rc=$?"
grep -E 'time: (first|again)' r-$T.err | awk '{n=$3; if(n!=p){printf "%s%s:",(p?"\n":""),n;p=n} printf " %s%s",($2=="first"?"first ":""),$7} END{print ""}'
grep '\[prefill\]' r-$T.err | tail -${P:-0}; grep -iE "error|VRAM:|mapped now|long prompts:" r-$T.err | cut -c1-230
