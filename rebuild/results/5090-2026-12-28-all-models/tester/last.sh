#!/bin/bash
cd /c/dev/referee/n1227/tester; export TIERLM_D4_PREFILL=1
OFF="TIERLM_Q4X_PREFILL_UNPACK=0 TIERLM_Q4X_PREFILL_NV4=0 TIERLM_Q4X_NORM_WIDE=0 TIERLM_HOT_EVEN=0"
E="python C:/dev/tierlm-rebuild/rebuild/referee/every-model.py C:/dev/referee/n1227/tester"; X=C:/dev/referee/n1227/cand/tierlm-server.exe; NG=speculative=false,dflash=false,draft_max=0
g(){ d=$1; shift; echo "[$d $(date +%H:%M:%S)]"; env "${@:2}" $E/$d $X $1; }
for m in nvfp4 qwen36 q4-iq3 q4-xl; do for d in off1 on1 on2 off2; do V=A=1; [ ${d%?} = off ] && V=TIERLM_HOT_EVEN=0; g e8b-$d $m:live_experts=true,vram_limit_mb=8000,$NG $V; done; done
for d in off1 on1; do V=A=1; [ $d = off1 ] && V="$OFF"; g iq0-$d flash-iq3 TIERLM_Q4X_PREFILL_IQ=0 $V; done
for m in q8-xl:$NG nemochonk:$NG flash-q4:$NG; do g off1 $m $OFF; g on1 $m A=1; g on2 $m A=1; g off2 $m $OFF; done
for m in q8-xl nemochonk oss120 flash-q4; do g on2 $m A=1; g off2 $m $OFF; done
for t in 1 2 3 4; do g sup-off $([ $t ] && echo super) $OFF; g sup-on super A=1; done
echo LASTDONE
