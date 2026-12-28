#!/bin/bash
# run.sh step|lens NAME [VAR=value ...]: the 120B against its saved exact answer
cd /c/dev/referee/nm-super || exit 1; K=$1; N=$2; shift 2
M="G:/Models/nvidia/Nemotron-3.5-Super-VL-120B-A12B/Q4_K_M/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_K_M-00001-of-00002.gguf"; S=$(date +%s)
A="@ids.txt"; [ $K = step ] && A="--step @ids.txt"; [ $K = lens ] && export TIERLM_PROMPT_LENS=${LENS:-17,33,48,65,100,129,160,193,224,250,275,290}
env TIERLM_CTX=${CTX:-8192} TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/nm-super/note TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_HOT=live "$@" timeout 280 ${B:-C:/dev/tierlm-rebuild/build-dev}/tierlm-logits.exe "$M" $A > $N.txt 2> $N.err
echo "rc=$? $(( $(date +%s) - S )) s, $(wc -l < $N.txt) lines"; grep -iE "engine:|error|RAM|loaded|SSD|drive|prefill" $N.err | cut -c1-330 | tail -${T:-14}
[ -s exact.bin ] && EXACT=exact.bin ./plain_ref.exe "$M" ids.txt $N.txt | tail -1
