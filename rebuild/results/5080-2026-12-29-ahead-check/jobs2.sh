# jobs2.sh JOB: more turns on the card (the other models; and what the first runs made worth running)
H=$(cd "$(dirname "$0")" && pwd); A=TIERLM_Q4X_PREFILL_AHEAD=1; S="bash $H/srv.sh"; R="bash $H/run.sh"
s8="TIERLM_VRAM_MB=8000 TIERLM_HOT=live"; ML=TIERLM_Q4X_MEM_LOG=1
Q36=C:/tierlm/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf; I36=C:/dev/referee/i8-families/w/ids-q36.txt
Q4K=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
NEMO=C:/tierlm/models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
case $1 in
q36l) export NOTE=none MODEL=$Q36 IDS=$I36; $R q36-off TIERLM_HOT=live; $R q36-on TIERLM_HOT=live $A; $R q36-onp TIERLM_HOT=live $A TIERLM_Q4X_PREFILL_AHEAD_POISON=1;;
q36p) export NOTE=none MODEL=$Q36 IDS=$I36 REPS=3 LENS=4096,16384; $R q36p-off1 TIERLM_HOT=live; $R q36p-on1 TIERLM_HOT=live $A; $R q36p-on2 TIERLM_HOT=live $A; $R q36p-off2 TIERLM_HOT=live;;
q36s) export MODEL=$Q36 PARTS=QH; $S q36s-off $ML; $S q36s-on $ML $A;;
q4kl) export NOTE=none MODEL=$Q4K; $R q4k-off TIERLM_HOT=live; $R q4k-on TIERLM_HOT=live $A; $R q4k-onp TIERLM_HOT=live $A TIERLM_Q4X_PREFILL_AHEAD_POISON=1;;
q4kp) export NOTE=none MODEL=$Q4K REPS=3 LENS=4096,16384; $R q4kp-off1 TIERLM_HOT=live; $R q4kp-on1 TIERLM_HOT=live $A; $R q4kp-on2 TIERLM_HOT=live $A; $R q4kp-off2 TIERLM_HOT=live;;
q4ks) export MODEL=$Q4K PARTS=QH; $S q4ks-off $ML; $S q4ks-on $ML $A;;
nemo) export MODEL=$NEMO PARTS=Q; $S nemo-on $A;;
*) echo "no job $1"; exit 2;;
esac
