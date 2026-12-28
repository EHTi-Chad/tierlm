#!/bin/bash
# warm.sh TAG "N..." [ENV=value]: warmed-up prompt speed, Qwen4 NVFP4 (one load a length)
. /dev/null; T=$1; L=$2; shift 2; Q=G:/Models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf
bash /c/dev/referee/prompt-data/pr.sh $T $Q "$L" TIERLM_Q4X_SHORT=0 TIERLM_PROMPT_REPEAT=${R:-4} "$@" >/dev/null
for n in $L; do echo "$T $n: $(grep 'time: again' /c/dev/referee/prompt-data/$T-$n.err | sed 's/.*s, //' | tr '\n' ' ')"; grep '\[prefill\]' /c/dev/referee/prompt-data/$T-$n.err | tail -${P:-1}; done
