until grep -q C-MEASURED /c/dev/referee/amd-hunt/mC.txt 2>/dev/null; do sleep 5; done
export PATH="/c/rocm-sdk/Lib/site-packages/_rocm_sdk_core/bin:$PATH"; cd /c/dev/referee/amd-hunt/probe; for r in 1 2; do echo "--- run $r"; timeout 120 ./round-gfx1036.exe; done; echo "--- ROCr"; GPU_ENABLE_PAL=0 timeout 120 ./round-gfx1036.exe; echo A-MEASURED
