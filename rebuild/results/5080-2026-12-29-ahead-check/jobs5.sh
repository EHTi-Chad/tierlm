# jobs5.sh JOB: the wrong codes of UD-Q4_K_M: is it a copy that overwrites an expert the layer before still reads? The builder's PLAIN switch makes every
# copy wait for the whole layer before, so then nothing should be wrong. And a repeat in tierlm-logits: 118 lengths
H=$(cd "$(dirname "$0")" && pwd); A=TIERLM_Q4X_PREFILL_AHEAD=1; S="bash $H/srv.sh"; R="bash $H/run.sh"
Q4K=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
Q36=C:/tierlm/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf
case $1 in
pl) export MODEL=$Q4K PARTS=HK; $S k-plain1 $A TIERLM_Q4X_PREFILL_AHEAD_PLAIN=1; $S k-on4 $A; $S k-plain2 $A TIERLM_Q4X_PREFILL_AHEAD_PLAIN=1; $S k-off3;;
lg) export NOTE=none MODEL=$Q4K LENS=$(seq -s, 2060 41 6980); $R kl-off TIERLM_HOT=live; $R kl-on TIERLM_HOT=live $A; $R kl-on2 TIERLM_HOT=live $A; $R kl-off2 TIERLM_HOT=live;;
nk) export PARTS=HK; $S n-on2 $A; VLIM=8000 $S n8-on1 $A; VLIM=12000 $S n12-on1 $A;;
q36k) export MODEL=$Q36 PARTS=HK; $S q36k-on $A; $S q36k-off;;
*) echo "no job $1"; exit 2;;
esac
