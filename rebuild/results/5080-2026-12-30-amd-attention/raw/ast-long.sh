# ast-long.sh: long prompts, greedy, experts held still: the same reply with the attention on the matrix units off and on? (AMD's choices on the 5080)
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
S=TIERLM_Q4X_TEST_AMD=1,TIERLM_Q4X_NORM_WIDE=0,TIERLM_Q4X_LATE_PLE=0,TIERLM_Q4X_ROUTER2=0,TIERLM_KV_LAYERS_RAM=0,TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0,TIERLM_Q4X_GDN_ONE=1,TIERLM_Q4X_TAPS_ONE=1,TIERLM_Q4X_COMMIT_ASYNC=1,TIERLM_Q4X_GROUP=1,TIERLM_Q4X_PLAN_FAST=1,TIERLM_Q4X_PICKS=1
export AB_WORK=C:/dev/referee/ab-st2 MODELS=C:/tierlm/models; O=/c/dev/referee/st-emu
python rebuild/referee/ab.py $X $N lookup=0 --hold --same --temp 0 --turns 2 --n 300 --prompts python,sum,essay,long,longer --tag a- --set off=$S,TIERLM_Q4X_PREFILL_TC=1,TIERLM_Q4X_PREFILL_STREAM=1 --set on=$S,TIERLM_Q4X_PREFILL_TC=1,TIERLM_Q4X_PREFILL_STREAM=1,TIERLM_Q4X_PREFILL_ATT_ST=1 > $O/text-ast.txt 2>&1
tail -9 $O/text-ast.txt; grep -h "prompt tokens" C:/dev/referee/ab-st2/a-*.log | cut -c1-150; grep -h "hot experts:" C:/dev/referee/ab-st2/a-*.log | cut -c1-60
