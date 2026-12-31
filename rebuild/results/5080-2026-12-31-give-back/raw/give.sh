# (D: seconds before the first; MB2: a second program 9 s after the first is gone)
# give.sh NAME SWITCHES MB SECONDS "key=json ..." [tokens]: one start; 6 s into the first reply another program takes MB of the card for SECONDS, gives it back
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export AB_WORK=C:/dev/referee/ab-give MODELS=C:/tierlm/models; mkdir -p $AB_WORK; [ -d $AB_WORK/tierlm-usage ] || cp -r C:/dev/referee/ab-st2/tierlm-usage $AB_WORK/
L=$AB_WORK/$1-$1-1.log; rm -f $L; E=$AB_WORK/$1-eater.txt
( for i in $(seq 1 1200); do grep -q "hot experts:" $L 2>/dev/null && break; sleep .1; done; sleep ${D:-6}; python /c/dev/referee/eater.py $3 $4; [ -n "$MB2" ] && sleep 9 && python /c/dev/referee/eater.py $MB2 6 ) > $E 2>&1 &
python rebuild/referee/ab.py $X $N lookup=4 $5 --seed --temp 0 --turns 1 --n ${6:-3000} --prompts human,python --tag $1- --set "$1=$2" > $AB_WORK/$1.txt 2>&1; wait
grep "ms a check\|FAILED\|ERROR\|loaded in" $AB_WORK/$1.txt; echo "-- eater"; awk 'NR<4||/took|gone|failed/' $E; tail -2 $E
echo "-- lending"; grep -h "VRAM lent\|no place\|error\|VRAM experts did" $L | cut -c1-230 | awk '/beyond the fixed/{n++; last=$0; if(n<3)print; next} {if(last!=""){print last; last=""} print} END{if(last!="")print last}' | tail -26
