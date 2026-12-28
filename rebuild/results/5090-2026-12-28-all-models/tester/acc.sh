#!/bin/bash
# acc.sh NAME MODEL IDS LENS|- [VAR=..]: word by word and whole prompts, OFF / ON (and single switches when SETS says so)
T=C:/dev/referee/n1227/tester; LG=C:/dev/referee/n1227/cand/tierlm-logits.exe; n=$1; M=G:/Models/$2; I=$3; L=$4; shift 4
mkdir -p $T/acc/$n; cd $T/acc/$n; cp $I ids
for s in ${SETS:-off on}; do
 case $s in off) V="TIERLM_Q4X_PREFILL_UNPACK=0 TIERLM_Q4X_PREFILL_NV4=0 TIERLM_Q4X_NORM_WIDE=0 TIERLM_HOT_EVEN=0";; on) V=A=1;;
 unp) V="TIERLM_Q4X_PREFILL_NV4=0 TIERLM_Q4X_NORM_WIDE=0 TIERLM_HOT_EVEN=0";; nv4) V="TIERLM_Q4X_PREFILL_UNPACK=0 TIERLM_Q4X_NORM_WIDE=0 TIERLM_HOT_EVEN=0";;
 norm) V="TIERLM_Q4X_PREFILL_UNPACK=0 TIERLM_Q4X_PREFILL_NV4=0 TIERLM_HOT_EVEN=0";; even) V="TIERLM_Q4X_PREFILL_UNPACK=0 TIERLM_Q4X_PREFILL_NV4=0 TIERLM_Q4X_NORM_WIDE=0";; esac
 for k in step lens; do [ $k = lens ] && [ "$L" = - ] && continue; [ $k = step ] && [ -n "$NOSTEP" ] && continue
  [ $k = step ] && { A=--step; P=A=1; } || { A=; P=TIERLM_PROMPT_LENS=$L; }
  t0=$(date +%s); env TIERLM_CTX=8192 TIERLM_STEP_TOP=300 TIERLM_VRAM_NOTE=$T/acc/$n/note-$s TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_SHOW_PLACEMENT=1 $V $P "$@" timeout 580 $LG $M $A @ids > $s-$k.txt 2> $s-$k.err
  echo "$n $s $k rc=$? $(( $(date +%s)-t0 ))s $(wc -l < $s-$k.txt) lines"; done; done
