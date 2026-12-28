#!/bin/bash
# step.sh NAME IDS EXACT [VAR=value ...]: Inkling 2 word by word on the engine against the saved exact answer
cd /c/dev/referee/ink || exit 1; N=$1; I=$2; X=$3; shift 3
M="C:/dev/models/Inkling-2-Mini-UD-Q8_K_XL.gguf"; S=$(date +%s)
env TIERLM_CTX=${CTX:-8192} TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/ink/note-$N TIERLM_MTP=0 TIERLM_DFLASH=0 "$@" timeout ${T:-280} ${B:-C:/dev/tierlm-rebuild/build-dev}/tierlm-logits.exe "$M" --step @$I > $N.txt 2> $N.err
echo "rc=$? $(( $(date +%s) - S )) s, $(wc -l < $N.txt) lines"; grep -iE "engine|error|loaded|can't|VRAM|experts" $N.err | cut -c1-260 | tail -${L:-14}
EXACT=$X ./plain_ref.exe "$M" $I $N.txt | tail -2
