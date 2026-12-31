# amd-emu.sh: AMD's choices on the 5080 (TIERLM_Q4X_TEST_AMD=1): greedy text and time a check, then prompts of about 300 to 11,000 tokens
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
B=TIERLM_Q4X_TEST_AMD=1,TIERLM_Q4X_NORM_WIDE=0,TIERLM_Q4X_LATE_PLE=0,TIERLM_Q4X_ROUTER2=0,TIERLM_KV_LAYERS_RAM=0
S=TIERLM_Q4X_GDN_ONE=1,TIERLM_Q4X_TAPS_ONE=1,TIERLM_Q4X_COMMIT_ASYNC=1,TIERLM_Q4X_GROUP=1,TIERLM_Q4X_PLAN_FAST=1,TIERLM_Q4X_PICKS=1
D=TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0
export AB_WORK=C:/dev/referee/ab-amd MODELS=C:/tierlm/models; O=/c/dev/referee/amd-emu; mkdir -p $O $AB_WORK
python rebuild/referee/ab.py $X $N lookup=0 --temp 0 --n 60 --prompts sum --tag first- --set none=$B > $O/first.txt 2>&1
python rebuild/referee/ab.py $X $N lookup=0 --hold --same --temp 0 --n 400 --prompts python,essay --tag t- --set base=$B,$D --set steps=$B,$D,$S --set all=$B,$D,$S,TIERLM_Q4X_PREFILL_TC=1 > $O/text.txt 2>&1
for w in base all; do V=$(echo $B | tr , ' '); [ $w = all ] && V="$V $(echo $S | tr , ' ') TIERLM_Q4X_PREFILL_TC=1"
  python rebuild/referee/small-card.py C:/dev/referee/amd-emu/$w $X prompts "$N" $V > $O/prompts-$w.txt 2>&1; done
echo finished
