#!/bin/bash
# long.sh NAME [VAR=value ...]: how fast whole prompts of real text (this project's own notes) are read, several lengths in one load; no exact answer
cd /c/dev/referee/nm-bolt || exit 1; N=$1; shift
M="G:/Models/nvidia/Nemotron-3.5-Bolt-74B-A9B-24GB/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"; S=$(date +%s)
[ -s long.ids ] || { cat /c/dev/tierlm-rebuild/docs/*.md > long.md; TIERLM_TEXT=C:/dev/referee/nm-bolt/long.md TIERLM_IDS_ONLY=1 exe-a/tierlm-logits.exe "$M" --step 1 2>/dev/null | tr ' ' '\n' | head -8200 | tr '\n' ' ' > long.ids; }
env TIERLM_CTX=131072 TIERLM_STEP_TOP=5 TIERLM_VRAM_NOTE=C:/dev/referee/nm-bolt/note-$N TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_PROMPT_LENS=${LENS:-512,1024,2048,8192,2048,1024,512} TIERLM_Q4X_PREFILL_PROF=2 "$@" timeout 200 ${B:-exe-a}/tierlm-logits.exe "$M" @long.ids > $N.txt 2> $N.err
echo "rc=$? $(( $(date +%s) - S )) s"; grep -iE "error|long prompts|\] [0-9]+ tokens:" $N.err | cut -c1-560
