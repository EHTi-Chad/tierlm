# jobs4.sh JOB: UD-Q4_K_M missed 2 of 8 codes in the server with the switch on (q4ks): is it the switch? And where the slower prompts come from
H=$(cd "$(dirname "$0")" && pwd); A=TIERLM_Q4X_PREFILL_AHEAD=1; S="bash $H/srv.sh"; R="bash $H/run.sh"
Q36=C:/tierlm/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf; I36=C:/dev/referee/i8-families/w/ids-q36.txt
Q4K=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
case $1 in
k1) export MODEL=$Q4K PARTS=HK; $S k-on1 $A; $S k-off1;;            k2) export MODEL=$Q4K PARTS=HK; $S k-off2; $S k-on2 $A;;
k3) export MODEL=$Q4K PARTS=HK; $S k-onp $A TIERLM_Q4X_PREFILL_AHEAD_POISON=1; $S k-on3 $A;;
kf) export MODEL=$Q4K PARTS=HK FIXED=1; $S kf-on $A; $S kf-off; ;;
n1) export PARTS=HK; $S n-on1 $A; $S n-off1;;
prof) export NOTE=none REPS=2 LENS=4096 TIERLM_HOT=live TIERLM_Q4X_PREFILL_PROF=2
  MODEL=$Q36 IDS=$I36 $R pr36-off; MODEL=$Q36 IDS=$I36 $R pr36-on $A; MODEL=$Q4K $R pr4k-off; MODEL=$Q4K $R pr4k-on $A;;
*) echo "no job $1"; exit 2;;
esac
