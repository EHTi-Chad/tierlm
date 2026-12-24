#!/bin/bash
# lens.sh TAG [ENV...]: 24 prompt lengths (or LENS=n1,n2,...), one load, against word by word (step.txt)
T=$1; shift; cd /c/dev/referee/prompt-data; export TIERLM_Q4X_HC_READ=1 TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0 TIERLM_CTX=131072 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_Q4X_SHORT=0
for x in "$@"; do export "$x"; done
TIERLM_PROMPT_LENS=${LENS:-$(seq -s, 150 80 1990)} C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe G:/Models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf @C:/dev/referee/prompt-data/p2000.ids > l-$T.txt 2> l-$T.err; grep -E "error|went to ggml" l-$T.err | head -2; python lens.py step.txt l-$T.txt
