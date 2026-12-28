#!/bin/bash
# step.sh NAME [VAR=value ...]: Bolt word by word on the engine against the saved exact answer
cd /c/dev/referee/nm-bolt || exit 1; N=$1; shift
M="G:/Models/nvidia/Nemotron-3.5-Bolt-74B-A9B-24GB/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
S=$(date +%s)
env TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/nm-bolt/note-$N TIERLM_MTP=0 TIERLM_DFLASH=0 "$@" timeout 240 ${B:-C:/dev/tierlm-rebuild/build-dev}/tierlm-logits.exe "$M" --step @ids.txt > $N.txt 2> $N.err
echo "rc=$? $(( $(date +%s) - S )) s, $(wc -l < $N.txt) lines"; grep -iE "engine|error|loaded|can't" $N.err | cut -c1-260 | tail -12
EXACT=exact.bin ./plain_ref.exe "$M" ids.txt $N.txt | tail -2
