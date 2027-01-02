# amd-pass/run2.sh: AMD's choices on the 5080, experts held still, greedy: the mixers in 3, 2 and 1 launches, DeltaNet's middle in one, the lighter wait; launches a check by kernel; the probe
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export AB_WORK=C:/dev/referee/ab-st2 MODELS=C:/tierlm/models
S=TIERLM_Q4X_TEST_AMD=1,TIERLM_Q4X_NORM_WIDE=0,TIERLM_Q4X_LATE_PLE=0,TIERLM_Q4X_ROUTER2=0,TIERLM_KV_LAYERS_RAM=0,TIERLM_Q4X_HC_READ=0,TIERLM_Q4X_GDN_ONE=1,TIERLM_Q4X_TAPS_ONE=1,TIERLM_Q4X_COMMIT_ASYNC=1,TIERLM_Q4X_GROUP=1,TIERLM_Q4X_PLAN_FAST=1,TIERLM_Q4X_PICKS=1,TIERLM_Q4X_PREFILL_TC=1,TIERLM_Q4X_PREFILL_STREAM=1,TIERLM_Q4X_PREFILL_ATT_ST=1,TIERLM_Q4X_PREFILL_STREAM_CUT=1,TIERLM_Q4X_GAPS=1,TIERLM_GRAPH_HASH=2,TIERLM_Q4X_PROBE=1
O=/c/dev/referee/amd-pass
python rebuild/referee/ab.py $X $N lookup=0 threads=6 --hold --same --temp 0 --turns 2 --n 400 --prompts python,essay --tag f- --set three=$S --set st=$S,TIERLM_Q4X_HC_ST=1 --set fused=$S,TIERLM_Q4X_HC_FUSED=1,TIERLM_Q4X_GDN_MID=1 --set fusedc=$S,TIERLM_Q4X_HC_FUSED=1,TIERLM_Q4X_GDN_MID=1,TIERLM_MBX_CLOCK=32 > $O/f.txt 2>&1
grep "ms a check\|, turn\|LOAD FAILED\|ERROR\|same\|DIFF\|probe" $O/f.txt
