#!/bin/bash
# gemma4-prof.sh 26b|e4b [ENV=value ...]: where a step's time goes, 128K context, 16-bit, 300 words. Uses the graphics card; nothing else may run.
D=C:/dev/referee/gemma4-data; M=$1; shift
case $M in 26b) F=G:/Models/unsloth/Gemma-4-26B-A4B-it/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf;; e4b) F=G:/Models/unsloth/Gemma-4-E4B-it/gemma-4-E4B-it-Q4_K_M.gguf;; *) echo "26b or e4b"; exit 1;; esac
export TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0 TIERLM_CTX=131072 TIERLM_TIMING=1 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_Q4X_PROF=32
for x in "$@"; do export "$x"; done
C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe "$F" --gen 300 @$D/$M/pr.ids 2> "$D/$M/prof.err" > /dev/null
echo "== $M $*"; grep -n 'a call' "$D/$M/prof.err" | tail -1 | cut -d: -f1 | { read n; tail -n +$n "$D/$M/prof.err"; }
