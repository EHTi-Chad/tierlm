#!/bin/bash
# mtp.sh NAME [VAR=value ...]: the 120B's draft block word by word; its input saved to NAME.hid
cd /c/dev/referee/nm-super || exit 1; N=$1; shift
M="G:/Models/nvidia/Nemotron-3.5-Super-VL-120B-A12B/Q4_K_M/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_K_M-00001-of-00002.gguf"; S=$(date +%s)
env TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/nm-super/note-mtp TIERLM_DFLASH=0 TIERLM_HOT=live TIERLM_SAVE_HIDDEN=C:/dev/referee/nm-super/$N.hid "$@" timeout 280 ${B:-C:/dev/tierlm-rebuild/build-dev}/tierlm-logits.exe "$M" --mtp-step @ids.txt > $N.txt 2> $N.err
echo "rc=$? $(( $(date +%s) - S )) s, $(wc -l < $N.txt) lines"; grep -iE "engine:|error|loaded|MTP|draft|can't" $N.err | cut -c1-330 | tail -12
