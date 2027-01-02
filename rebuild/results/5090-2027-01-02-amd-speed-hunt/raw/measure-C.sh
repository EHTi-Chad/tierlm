until grep -q D-MEASURED /c/dev/referee/amd-hunt/mD.txt 2>/dev/null; do sleep 5; done
export MODELS=G:/Models PYTHONIOENCODING=utf-8 PATH="/c/rocm-sdk/Lib/site-packages/_rocm_sdk_core/bin:$PATH"
cd /c/dev/referee/amd-hunt/probe; ./memvmm-gfx1036.exe; GPU_MAX_RESOURCE_CACHE_SIZE=16 ./memvmm-gfx1036.exe
O=C:/dev/referee/amd-hunt/mC; mkdir -p $O
AB_WORK=$O python C:/dev/tierlm-rebuild/rebuild/referee/ab.py C:/dev/tierlm-rebuild/build-amd-igpu/tierlm-server.exe unsloth/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --set def=TIERLM_LEND_LOG=1 --set cache16=TIERLM_LEND_LOG=1,GPU_MAX_RESOURCE_CACHE_SIZE=16 --seed --temp 0 --prompts sum,long,sum --n 120 2>&1 | grep -aE "tok/s|FAILED|ERROR|stopped"
grep -ahiE "lent|VRAM experts did" $O/def-1.log | tail -25 | cut -c1-220; echo ---- cache16; grep -ahiE "lent|VRAM experts did" $O/cache16-1.log | tail -25 | cut -c1-220; echo C-MEASURED
