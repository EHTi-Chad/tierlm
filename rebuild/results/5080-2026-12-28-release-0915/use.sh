#!/bin/bash
# use.sh NAME FOLDER FILE [KEY=VALUE ...]: as live.sh, but small-card.py's "use" (code, a 2,500-token prompt with a hidden code, essay): for models from the SSD, whose long prompts take minutes
R=C:/dev/tierlm-rebuild; O=C:/dev/referee/rel0915/use; n=$1; export MODELS=$2; f=$3; shift 3; mkdir -p $O; i=0
for t in ${ORDER:-old new new old}; do i=$((i+1)); X=$R/build-release/tierlm-server.exe; [ $t = old ] && X=$R/dist/tierlm-0.9.14-windows/tierlm-server.exe
 timeout 1500 python $R/rebuild/referee/small-card.py $O/$n-$i-$t $X use $f live_experts=true "$@" > $O/$n-$i-$t.out 2>&1; grep -m1 '^{' $O/$n-$i-$t.out | cut -c1-420; done
