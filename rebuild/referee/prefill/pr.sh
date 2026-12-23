#!/bin/bash
# pr.sh TAG MODEL "N1 N2 ..." [ENV=value ...]: one prompt a length read at once by tierlm-logits; last logits to TAG-N.txt, time from its log. Uses the card.
T=$1; M=$2; L=$3; shift 3; D=C:/dev/referee/prompt-data; LG=C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe
export TIERLM_Q4X_HC_READ=1 TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0 TIERLM_CTX=${CTX:-131072} TIERLM_TIMING=1 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0
for x in "$@"; do export "$x"; done
for n in $L; do tr ' ' '\n' < $D/ids.txt | head -$n | tr '\n' ' ' > $D/p$n.ids; $LG "$M" @$D/p$n.ids > $D/$T-$n.txt 2> $D/$T-$n.err; r=$?; echo "$T $n rc=$r $(grep -E 'time: prompt|time: eval|time:' $D/$T-$n.err | grep -v load | tail -1)"; grep -iE "prefill|prompt.*engine|error" $D/$T-$n.err | cut -c1-200 | head -3; done
