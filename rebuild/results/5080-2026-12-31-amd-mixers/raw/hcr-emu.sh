# hcr-emu.sh: what the one-launch mixer could give AMD: NVIDIA's own k_hc_read on or off, all else AMD's choices, experts held still
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export AB_WORK=C:/dev/referee/ab-st2 MODELS=C:/tierlm/models
S=TIERLM_Q4X_TEST_AMD=1,TIERLM_Q4X_NORM_WIDE=0,TIERLM_Q4X_LATE_PLE=0,TIERLM_Q4X_ROUTER2=0,TIERLM_KV_LAYERS_RAM=0,TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0,TIERLM_Q4X_GDN_ONE=1,TIERLM_Q4X_TAPS_ONE=1,TIERLM_Q4X_COMMIT_ASYNC=1,TIERLM_Q4X_GROUP=1,TIERLM_Q4X_PLAN_FAST=1,TIERLM_Q4X_PICKS=1,TIERLM_Q4X_PREFILL_TC=1,TIERLM_Q4X_PREFILL_STREAM=1,TIERLM_Q4X_PREFILL_ATT_ST=1,TIERLM_Q4X_PREFILL_STREAM_CUT=1
O=/c/dev/referee/hcr-emu; mkdir -p $O
python rebuild/referee/ab.py $X $N lookup=0 --hold --same --temp 0 --turns 2 --n 400 --prompts python,essay --tag h- --set off=$S,TIERLM_Q4X_HC_READ=0 --set on=$S,TIERLM_Q4X_HC_READ=1 > $O/ab.txt 2>&1; grep "ms a check\|, turn\|same\|DIFF" $O/ab.txt
grep -hi "HC_READ\|mixer" /c/dev/referee/ab-st2/h-on-1.log | cut -c1-200 | head -4
python rebuild/referee/ab.py $X $N lookup=0 --hold --same --temp 0 --turns 1 --n 200 --prompts python --tag hp- --set off=$S,TIERLM_Q4X_HC_READ=0,TIERLM_Q4X_PROF=1 > $O/prof.txt 2>&1
grep -hiE "prof|ms" /c/dev/referee/ab-st2/hp-off-1.log | cut -c1-700 | tail -30
