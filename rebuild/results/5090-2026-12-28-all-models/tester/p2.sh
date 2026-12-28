#!/bin/bash
cd /c/dev/referee/n1227/tester; export TIERLM_D4_PREFILL=1
OFF="TIERLM_Q4X_PREFILL_UNPACK=0 TIERLM_Q4X_PREFILL_NV4=0 TIERLM_Q4X_NORM_WIDE=0 TIERLM_HOT_EVEN=0"
r(){ d=$1; s=$2; shift 2; [ $s = off ] && V="$OFF" || V=A=1; echo "[$d $(date +%H:%M:%S) card $(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader)]"; env $V python C:/dev/tierlm-rebuild/rebuild/referee/every-model.py C:/dev/referee/n1227/tester/$d C:/dev/referee/n1227/cand/tierlm-server.exe "$@"; }
NG=speculative=false,dflash=false,draft_max=0
case $1 in
 key) for m in qwen36 nvfp4 q38-q6 coder14 gemma3-12 oss20 nvfp4:$NG q38-q6:$NG; do r off1 off $m; r on1 on $m; r on2 on $m; r off2 off $m; done;;
 mid) for m in oss20-b gemma4-26 gemma4-e4b bolt inkling2 moonlight:ctx=8192 sn-q8 sn-bf16 q4-iq3 q4-xl q4-gsq q38-q3 q38-q8 sn-q8:$NG q4-iq3:$NG q4-xl:$NG q4-gsq:$NG q38-q3:$NG q38-q8:$NG; do r off1 off $m; r on1 on $m; done;;
 slow) for m in q8-xl nemochonk oss120 super flash-q4 flash-iq3 v4; do r off1 off $m; r on1 on $m; done;;
 *) for m in $2; do for s in $3; do r $s ${s%%[0-9]*} $m; done; done;;
esac; echo PART-DONE
