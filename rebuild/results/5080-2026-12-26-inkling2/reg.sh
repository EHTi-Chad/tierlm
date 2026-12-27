#!/bin/bash
# reg.sh old|new MODEL...: prompts of 5 lengths read at once, then 24 tokens word by word, into reg/, to compare two builds
cd /c/dev/referee/ink; B=$1; shift; [ $B = old ] && D=build-release || D=build-dev
for m in "$@"; do for k in lens step; do S=$(date +%s)
[ $k = lens ] && A="" || A=--step; I=reg/ids; [ $k = step ] && { cut -d' ' -f1-24 reg/ids > reg/ids24; I=reg/ids24; }
env TIERLM_CTX=4096 TIERLM_STEP_TOP=50 TIERLM_VRAM_NOTE=C:/dev/referee/ink/reg/note-$B TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_PROMPT_LENS=$([ $k = lens ] && echo 40,130,300,600,900) timeout 100 C:/dev/tierlm-rebuild/$D/tierlm-logits.exe C:/dev/models/$m $A @$I > reg/$m.$k.$B 2> reg/$m.$k.$B.err
echo "$B $m $k rc=$? $(( $(date +%s)-S )) s, $(wc -l < reg/$m.$k.$B) lines, $(grep -c 'at once' reg/$m.$k.$B.err) at once"; done; done
