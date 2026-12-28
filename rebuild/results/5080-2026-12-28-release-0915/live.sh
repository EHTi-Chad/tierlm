#!/bin/bash
# live.sh NAME FOLDER FILE [KEY=VALUE ...]: 0.9.14 and the new build in turns (old, new, new, old; ORDER changes it) with the VRAM experts following, small-card.py's prompts test
R=C:/dev/tierlm-rebuild; O=C:/dev/referee/rel0915/live; n=$1; export MODELS=$2; f=$3; shift 3; mkdir -p $O; i=0
for t in ${ORDER:-old new new old}; do i=$((i+1)); X=$R/build-release/tierlm-server.exe; [ $t = old ] && X=$R/dist/tierlm-0.9.14-windows/tierlm-server.exe
 timeout 1500 python $R/rebuild/referee/small-card.py $O/$n-$i-$t $X prompts $f live_experts=true "$@" > $O/$n-$i-$t.out 2>&1; grep -m1 '^{' $O/$n-$i-$t.out | cut -c1-420; done
