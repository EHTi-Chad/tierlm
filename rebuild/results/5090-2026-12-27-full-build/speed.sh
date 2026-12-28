#!/bin/bash
# speed.sh PART: ask, prompt, cpp, spill. One start of the server at a time, 0.9.14 and this build in turns. Uses the graphics card.
D=/c/dev/tierlm-rebuild/rebuild/results/5090-2026-12-27-full-build; NEW=C:/dev/tierlm-rebuild/build-release/tierlm-server.exe; OLD=C:/dev/referee/n1227/src-0914/build/tierlm-server.exe
r(){ b=$1; t=$2; shift 2; X=$NEW; [ $b = old ] && X=$OLD; echo "== $t-$b"; python $D/run.py $X $t-$b "$@"; }
case $1 in
 ask) for f in q4 iq3 nvfp4; do r new ask-$f $f 131072 f16 ask,needle9000,needle35000,cpp,cpp,essay; done;;
 prompt) for k in 1 2 3; do for b in old new; do r $b prompt$k nvfp4 262144 f16 fill64800,needle64800,fill64800,cpp1500; done; done;;   # (74,200 tokens: CHARS=3.72 a token is too many for this text)
 long) for k in 1 2; do for b in old new; do CHARS=3.249 r $b long$k nvfp4 262144 f16 fill64800,needle64800; done; done;;
 cpp) for k in ${K:-1 2 3}; do for b in $([ $((k%2)) = 1 ] && echo old new || echo new old); do r $b cpp$k nvfp4 262144 f16 cpp200,cpp,cpp,cpp,cpp; done; done;;
 slip) J=cpp2600,cpp2600,cpp2600,cpp2600,cpp2600,cpp2600,cpp2600,cpp2600,cpp2600,cpp2600; r new slip-noguess nvfp4 262144 f16 $J speculative=false dflash=false lookup=0; r new slip-guess nvfp4 262144 f16 $J; r new slip-q4 q4 131072 f16 $J;;
esac
