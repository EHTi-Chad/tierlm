# sw.sh TAG TURNS PROMPTS N "SETS..." : Qwen4 NVFP4, 5080, 128K, f16, DFlash 4, greedy, experts held, the clock out of every choice: same text, so ms a check compares
cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check; G=$1 T=$2 P=$3 N=$4; shift 4
M=${MODEL:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}; F="TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0"
S=""; for s in "$@"; do n=${s%%=*}; r=${s#*=}; [ "$r" = "$s" ] && S="$S --set $n=$F" || S="$S --set $n=$F,$r"; done
python rebuild/referee/ab.py ${EXE:-C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe} $M lookup=0 vram_limit_mb=14500 --hold --same --temp 0 --turns $T --n $N --prompts $P --tag $G- $S
