# st-emu.sh: the streamed products (TIERLM_Q4X_PREFILL_STREAM) with AMD's choices on the 5080: greedy text off and on, then prompts of about 300 to 11,000 tokens off and on
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
B=TIERLM_Q4X_TEST_AMD=1,TIERLM_Q4X_NORM_WIDE=0,TIERLM_Q4X_LATE_PLE=0,TIERLM_Q4X_ROUTER2=0,TIERLM_KV_LAYERS_RAM=0
S=TIERLM_Q4X_GDN_ONE=1,TIERLM_Q4X_TAPS_ONE=1,TIERLM_Q4X_COMMIT_ASYNC=1,TIERLM_Q4X_GROUP=1,TIERLM_Q4X_PLAN_FAST=1,TIERLM_Q4X_PICKS=1,TIERLM_Q4X_PREFILL_TC=1
export AB_WORK=C:/dev/referee/ab-st MODELS=C:/tierlm/models; O=/c/dev/referee/st-emu; mkdir -p $O $AB_WORK
python rebuild/referee/ab.py $X $N lookup=0 --hold --same --temp 0 --n 300 --prompts python,sum --tag t- --set off=$B,$S,TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0 --set on=$B,$S,TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0,TIERLM_Q4X_PREFILL_STREAM=1 > $O/text.txt 2>&1
for w in off on off2 on2; do V="$(echo $B,$S | tr , ' ')"; case $w in on*) V="$V TIERLM_Q4X_PREFILL_STREAM=1";; esac
  python rebuild/referee/small-card.py C:/dev/referee/st-emu/$w $X prompts "$N" $V > $O/prompts-$w.txt 2>&1; done
echo finished
