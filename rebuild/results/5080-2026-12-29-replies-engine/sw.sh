# sw.sh TAG TURNS PROMPTS N "SETS..." : as 5080-2026-12-28-replies/sw.sh (greedy, experts held, the clock out of every choice), on port 8061 with this test's own folder; KV: more settings, key=json
export AB_WORK=C:/dev/referee/replies-eng/ab; G=$1 T=$2 P=$3 N=$4; shift 4
M=${MODEL:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}; F="TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0"
S=""; for s in "$@"; do n=${s%%=*}; r=${s#*=}; [ "$r" = "$s" ] && S="$S --set $n=$F" || S="$S --set $n=$F,$r"; done
python C:/dev/tierlm-rebuild/rebuild/results/5080-2026-12-29-replies-engine/ab8061.py ${EXE:-C:/dev/tierlm-rebuild/build-dev/tierlm-server.exe} $M lookup=0 vram_limit_mb=${VRAM:-14500} $KV --hold --same --temp 0 --turns $T --n $N --prompts $P --tag $G- $S
