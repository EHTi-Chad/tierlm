until grep -q F-MEASURED /c/dev/referee/amd-hunt/mF.txt; do sleep 5; done
export MODELS=G:/Models PYTHONIOENCODING=utf-8 PATH="/c/rocm-sdk/Lib/site-packages/_rocm_sdk_core/bin:$PATH"
cd /c/dev/referee/amd-hunt/probe; for r in 1 2; do echo "--- probe, run $r"; ./vmm-gfx1036.exe; done
O=C:/dev/referee/amd-hunt/mD; mkdir -p $O
AB_WORK=$O python C:/dev/tierlm-rebuild/rebuild/referee/ab.py C:/dev/tierlm-rebuild/build-amd-igpu/tierlm-server.exe unsloth/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --set def --set kb256=TIERLM_AMD_COPY_KB=256 --set kb0=TIERLM_AMD_COPY_KB=0 --set cpu2=TIERLM_Q4X_PREFILL_CPU=2 --seed --turns 2 --temp 0 --prompts sum,long --n 60 2>&1 | grep -aE "tok/s|FAILED|ERROR|stopped"
for f in $O/*.log; do echo "$(basename $f): $(grep -ahE 'chat: [0-9]+ prompt' $f | grep -oE '[0-9]+ read at [0-9]+ tok/s' | paste -sd' ')"; done
head -c 300 $O/def-1-long.txt; echo; head -c 300 $O/cpu2-1-long.txt; echo; echo D-MEASURED
