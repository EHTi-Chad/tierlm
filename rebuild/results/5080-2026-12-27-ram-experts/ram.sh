# ram.sh TAG EXE TURNS N PROMPTS NAME=SWITCHES... : clock out of it, same text; the RAM experts' timer lines after the speeds. MODEL: another file
cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check; G=$1 X=$2 T=$3 N=$4 P=$5; shift 5
M=${MODEL:-C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
F=TIERLM_LEND_VRAM=0,TIERLM_LIVE_MB=8,TIERLM_LIVE_SHARE=1000,TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=${ADAPT:-0}
S=""; for s in "$@"; do S="$S --set ${s%%=*}=$F,${s#*=}"; done
python rebuild/referee/ab.py $X $M lookup=0 vram_limit_mb=14500 --turns $T --temp 0 --seed --same --n $N --prompts $P --tag $G- $S > $AB_WORK/ram-$G.txt 2>&1
grep -E 'ms a check|FAILED|ERROR|same text|DIFFERS|turn|Error' $AB_WORK/ram-$G.txt
for f in $AB_WORK/$G-*.log; do echo "-- $(basename $f)"; grep -hE "ram experts|q4x gaps\] 64|error|didn't" $f | cut -c10-330 | tail -8; done
