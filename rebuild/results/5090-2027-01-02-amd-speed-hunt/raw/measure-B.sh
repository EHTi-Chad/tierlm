until grep -q E-MEASURED /c/dev/referee/amd-hunt/mE.txt 2>/dev/null; do sleep 5; done
export MODELS=G:/Models PYTHONIOENCODING=utf-8 PATH="/c/rocm-sdk/Lib/site-packages/_rocm_sdk_core/bin:$PATH"
O=C:/dev/referee/amd-hunt/mB; mkdir -p $O; AB="python C:/dev/tierlm-rebuild/rebuild/referee/ab.py C:/dev/tierlm-rebuild/build-amd-igpu/tierlm-server.exe unsloth/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
echo "=== plain timing"; AB_WORK=$O/t $AB --set def --set router2=TIERLM_Q4X_ROUTER2=1 --turns 2 --temp 0 --prompts essay --n 150 --same 2>&1 | grep -aE "tok/s|FAILED|ERROR|stopped|same|DIFFERS"
echo "=== by stage"; AB_WORK=$O/p $AB --set def=TIERLM_Q4X_PROF=32 --set router2=TIERLM_Q4X_PROF=32,TIERLM_Q4X_ROUTER2=1 --temp 0 --prompts essay --n 100 2>&1 | grep -aE "tok/s,|FAILED|ERROR|stopped"
for s in def router2; do echo "--- $s"; grep -aiE "prof|stage|router" $O/p/$s-1.log | tail -45 | cut -c1-200; done
for s in def router2; do echo "--- text $s"; head -c 500 $O/t/$s-1-essay.txt; echo; done; echo B-MEASURED
