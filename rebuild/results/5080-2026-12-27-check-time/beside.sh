# beside.sh TURNS PROMPTS N TAG KV... : moves beside the guess (new) against after the check (old), same learned experts, moving
cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check; T=$1 P=$2 N=$3 G=$4; shift 4
M=${MODEL:-C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf}
python rebuild/referee/ab.py C:/dev/referee/full/tierlm-server-beside.exe $M lookup=6 "$@" --turns $T --temp ${TEMP_:-0} --seed --same --n $N --prompts $P --tag $G- --set new=${E}TIERLM_LIVE_BESIDE=1 --set old=${E}TIERLM_LIVE_BESIDE=0
