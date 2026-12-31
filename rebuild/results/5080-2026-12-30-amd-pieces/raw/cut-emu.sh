# cut-emu.sh: AMD's streamed products in pieces (TIERLM_Q4X_PREFILL_STREAM_CUT), AMD's choices on the 5080: speeds off, on, on, off; then a profile of each; then the next word's probabilities
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf; export MODELS=C:/tierlm/models
S="TIERLM_Q4X_TEST_AMD=1 TIERLM_Q4X_NORM_WIDE=0 TIERLM_Q4X_LATE_PLE=0 TIERLM_Q4X_ROUTER2=0 TIERLM_KV_LAYERS_RAM=0 TIERLM_Q4X_GDN_ONE=1 TIERLM_Q4X_TAPS_ONE=1 TIERLM_Q4X_COMMIT_ASYNC=1 TIERLM_Q4X_GROUP=1 TIERLM_Q4X_PLAN_FAST=1 TIERLM_Q4X_PICKS=1 TIERLM_Q4X_PREFILL_TC=1 TIERLM_Q4X_PREFILL_STREAM=1 TIERLM_Q4X_PREFILL_ATT_ST=1"
O=/c/dev/referee/cut-emu; mkdir -p $O; A=TIERLM_Q4X_PREFILL_STREAM_CUT=1
run() { w=$1; shift; python rebuild/referee/small-card.py C:/dev/referee/cut-emu/$w $X prompts "$N" $S "$@" > $O/$w.txt 2>&1; grep '^{' $O/$w.txt; grep -h "in pieces\|FAIL\|failed" $O/$w/log.txt | cut -c1-200; }
run off; run on $A; run on2 $A; run off2
run poff TIERLM_Q4X_PREFILL_PROF=2; run pon $A TIERLM_Q4X_PREFILL_PROF=2
for w in poff pon; do echo "-- $w"; grep -h "\[prefill\] [0-9]* tokens" $O/$w/log.txt | cut -c11-900; done
