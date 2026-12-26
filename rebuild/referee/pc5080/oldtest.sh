# oldtest.sh SM CC: the older card's code on V4's test files, OLMoE and GLM, each against the exact answer
SM=$1 CC=$2; export LG=/c/dev/tierlm-rebuild/build-sm$SM-test/tierlm-logits.exe TIERLM_Q4X_TEST_CC=$CC
cd /c/dev/referee/ds4; M=C:/dev/models/ds4-test; f='exit [1-9]|KL|rror|refus|test: kernels'
echo "== sm_$SM"
T=280 bash t.sh c $M-c.gguf i300 c.x300 o$SM 2>&1 | grep -E "$f"; grep -h "a test:" c.o$SM.err | head -1
T=100 bash t.sh b $M-b.gguf i300 b.x300 o$SM 2>&1 | grep -E "$f"
T=100 bash t.sh c $M-c.gguf i300 c.x300 p$SM TIERLM_HOT=live TIERLM_VRAM_MB=2600 TIERLM_COLD_MAPPED=6 TIERLM_RAM_POOL_MB=2000 2>&1 | grep -E "$f|RAM pool: [0-9]"
