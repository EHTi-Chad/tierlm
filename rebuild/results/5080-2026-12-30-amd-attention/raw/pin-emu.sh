# ast-emu.sh: AMD's attention on the matrix units (TIERLM_Q4X_PREFILL_ATT_ST) with AMD's choices on the 5080. MODE check: every sparse piece also done the old way; speed: off, on, on, off
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; N=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf; export MODELS=C:/tierlm/models
S="TIERLM_Q4X_TEST_AMD=1 TIERLM_Q4X_NORM_WIDE=0 TIERLM_Q4X_LATE_PLE=0 TIERLM_Q4X_ROUTER2=0 TIERLM_KV_LAYERS_RAM=0 TIERLM_Q4X_GDN_ONE=1 TIERLM_Q4X_TAPS_ONE=1 TIERLM_Q4X_COMMIT_ASYNC=1 TIERLM_Q4X_GROUP=1 TIERLM_Q4X_PLAN_FAST=1 TIERLM_Q4X_PICKS=1 TIERLM_Q4X_PREFILL_TC=1 TIERLM_Q4X_PREFILL_STREAM=1"
O=/c/dev/referee/ast-emu; mkdir -p $O; A=TIERLM_Q4X_PREFILL_ATT_ST=1
run() { w=$1; shift; python rebuild/referee/small-card.py C:/dev/referee/ast-emu/$w $X prompts "$N" $S "$@" > $O/$w.txt 2>&1; grep '^{' $O/$w.txt; grep -h "attention on the matrix\|sparse attention in\|FAIL\|failed" $O/$w/log.txt | cut -c1-200; }
if [ "$1" = check ]; then run check $A TIERLM_Q4X_PF_SPARSE_CHECK=1; grep -h "sparse check" $O/check/log.txt | cut -c11-260 | awk 'NR%20==1' | head -20; grep -h "sparse check" $O/check/log.txt | grep -vc " 0 wrong lists"; grep -c "sparse check" $O/check/log.txt
elif [ "$1" = pin ]; then run lock $A; run old $A TIERLM_PIN_WEIGHTS=0 TIERLM_PIN_PARTS=0 TIERLM_Q4X_PREFILL_STAGE=0; run stage $A TIERLM_PIN_WEIGHTS=0 TIERLM_Q4X_PREFILL_STAGE=4; grep -h "page-locked\|RAM:" $O/{lock,old,stage}/log.txt | cut -c1-220
else run off; run on $A; run on2 $A; run off2; fi
