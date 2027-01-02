until grep -q B-MEASURED /c/dev/referee/amd-hunt/mB.txt 2>/dev/null; do sleep 5; done
export MODELS=G:/Models PYTHONIOENCODING=utf-8 PATH="/c/rocm-sdk/Lib/site-packages/_rocm_sdk_core/bin:$PATH"; cd /c/dev/referee/amd-hunt/probe
./memone-gfx1036.exe; for v in GPU_RESOURCE_CACHE_SIZE=64 GPU_MAX_RESOURCE_CACHE_SIZE=16; do echo "--- $v"; env $v ./memone-gfx1036.exe; done
O=C:/dev/referee/amd-hunt/mN; mkdir -p $O; L="TIERLM_LEND_LOG=1"
AB_WORK=$O python ../ab-parts.py C:/dev/tierlm-rebuild/build-amd-igpu/tierlm-server.exe unsloth/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ctx=32768 vram_limit_mb=15000 --set test6=TIERLM_FREE_WINDOWS=1,$L --set cured=TIERLM_FREE_WINDOWS=1,GPU_RESOURCE_CACHE_SIZE=64,$L --set test5=TIERLM_FREE_WINDOWS=0,$L --seed --temp 0 --prompts part1,part2,part3 --n 40 2>&1 | grep -aE "tok/s,|loaded|FAILED|ERROR|stopped"
for s in test6 cured test5; do echo "--- $s"; grep -aE "chat: |prompt isn|no room|lent|VRAM experts did" $O/$s-1.log | cut -c1-230; done; echo N-MEASURED
