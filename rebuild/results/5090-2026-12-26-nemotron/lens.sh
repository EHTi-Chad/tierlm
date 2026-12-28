#!/bin/bash
# lens.sh NAME [VAR=value ...]: Bolt's whole prompts at 12 lengths against the saved exact answer
cd /c/dev/referee/nm-bolt || exit 1; N=$1; shift
M="G:/Models/nvidia/Nemotron-3.5-Bolt-74B-A9B-24GB/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"; S=$(date +%s)
env TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/nm-bolt/note-$N TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_PROMPT_LENS=${LENS:-17,33,48,65,100,129,160,193,224,250,275,290} "$@" timeout 200 ${B:-C:/dev/tierlm-rebuild/build-dev}/tierlm-logits.exe "$M" @ids.txt > $N.txt 2> $N.err
echo "rc=$? $(( $(date +%s) - S )) s, $(wc -l < $N.txt) lines"; grep -iE "engine:|error|prefill" $N.err | cut -c1-600 | tail -${T:-8}
EXACT=exact.bin ./plain_ref.exe "$M" ids.txt $N.txt | tail -1
