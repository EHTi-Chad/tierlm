# amd-pass/run.sh: AMD's choices (start choice 1 of amd-test5) on the 5080, 128K f16 against 256K q8_0: launches a check, stages, waits
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export AB_WORK=C:/dev/referee/ab-st2 MODELS=C:/tierlm/models
S=TIERLM_Q4X_TEST_AMD=1,TIERLM_Q4X_NORM_WIDE=0,TIERLM_Q4X_LATE_PLE=0,TIERLM_Q4X_ROUTER2=0,TIERLM_KV_LAYERS_RAM=0,TIERLM_Q4X_HC_READ=0,TIERLM_Q4X_HC_ST=1,TIERLM_Q4X_GDN_ONE=1,TIERLM_Q4X_TAPS_ONE=1,TIERLM_Q4X_COMMIT_ASYNC=1,TIERLM_Q4X_GROUP=1,TIERLM_Q4X_PLAN_FAST=1,TIERLM_Q4X_PICKS=1,TIERLM_Q4X_PREFILL_TC=1,TIERLM_Q4X_PREFILL_STREAM=1,TIERLM_Q4X_PREFILL_ATT_ST=1,TIERLM_Q4X_PREFILL_STREAM_CUT=1,TIERLM_Q4X_GAPS=1,TIERLM_Q4X_PROF=32,TIERLM_GRAPH_HASH=1
O=/c/dev/referee/amd-pass
python rebuild/referee/ab.py $X $N lookup=4 threads=6 --seed --temp 0 --turns 1 --n 800 --prompts python,human --tag p128- --set amd=$S > $O/p128.txt 2>&1
python rebuild/referee/ab.py $X $N lookup=4 threads=6 ctx=262144 'kv_type="q8_0"' --seed --temp 0 --turns 1 --n 800 --prompts python,human --tag p256- --set amd=$S > $O/p256.txt 2>&1
grep "ms a check\|, turn\|LOAD FAILED\|ERROR" $O/p128.txt $O/p256.txt
