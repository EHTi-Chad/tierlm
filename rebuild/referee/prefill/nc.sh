#!/bin/bash
# nc.sh WHAT TAG [ENV=value ...]: NemoChonk's prompt reader, UD-Q8_K_XL, 5090. Uses the card. One at a time: two models don't fit.
#   step   word by word, 2,000 tokens (the reference, once)     lens   24 prompt lengths in one load, against it     speed  N="2000" warmed up
W=$1; T=$2; shift 2; D=C:/dev/referee/nemochonk-data/prompt; mkdir -p $D; cd $D; LG=C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe
M=$(ls G:/Models/unsloth/NemoChonk*/*UD-Q8_K_XL-00001-of-*.gguf | head -1)
[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 4000 ] || { echo "the card is in use: not run"; exit 1; }
export TIERLM_Q4X_HC_READ=1 TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_BF16_Q8=1 TIERLM_SPLIT=experts TIERLM_CTX=${CTX:-131072} TIERLM_TIMING=1
for x in "$@"; do export "$x"; done
IDS=C:/dev/referee/nemochonk-data/ids.txt; tr -s ' \r\n' '\n' < $IDS | grep . | head -${MAX:-2000} > p.ids
case $W in
step)  TIERLM_STEP_TOP=40 $LG "$M" --step @$D/p.ids > step.txt 2> step.err; wc -l step.txt ;;
lens)  TIERLM_PROMPT_LENS=$(seq -s, 150 80 1990) $LG "$M" @$D/p.ids > l-$T.txt 2> l-$T.err; python C:/dev/tierlm-rebuild/rebuild/referee/prefill/lens.py step.txt l-$T.txt; grep -iE "error|went to ggml|long prompts|refused" l-$T.err | head -4 ;;
speed) for n in ${N:-2000}; do head -$n p.ids > p$n.ids; TIERLM_PROMPT_REPEAT=${R:-4} $LG "$M" @$D/p$n.ids > s-$T-$n.txt 2> s-$T-$n.err; echo "$T $n: $(grep 'time: again' s-$T-$n.err | sed 's/.*s, //' | tr '\n' ' ')"; grep '\[prefill\]' s-$T-$n.err | tail -1; grep -iE "error|went to ggml|VRAM:|lent:|long prompts" s-$T-$n.err | head -5; done ;;
esac
