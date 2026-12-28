#!/bin/bash
# lens.sh NAME IDS EXACT LENGTHS [VAR=value ...]: whole prompts of several lengths, one load, against the saved exact answer
cd /c/dev/referee/ink || exit 1; N=$1; I=$2; X=$3; P=$4; shift 4
M="C:/dev/models/Inkling-2-Mini-UD-Q8_K_XL.gguf"; S=$(date +%s)
env TIERLM_CTX=${CTX:-8192} TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/ink/${NOTE:-note-lens} TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_PROMPT_LENS=$P "$@" timeout ${T:-170} ${LG:-C:/dev/tierlm-rebuild/build-dev/tierlm-logits.exe} "$M" @$I > $N.lens 2> $N.lerr
echo "rc=$? $(( $(date +%s) - S )) s, $(wc -l < $N.lens) lines"
grep -iE "error|failed|at once|refus|RAM pool|\[prefill\]" $N.lerr | cut -c1-${W:-420} | tail -${L:-12}
EXACT=$X ./plain_ref.exe "$M" $I $N.lens | tail -n ${R:-2}
