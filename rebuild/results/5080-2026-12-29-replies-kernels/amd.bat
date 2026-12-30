@echo off
call C:\rocm-sdk\Scripts\activate.bat
for /f "usebackq delims=" %%i in (`rocm-sdk path --root`) do set "HIP_PATH=%%i"
set "HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode"
cd /d C:\dev\referee\replies-kern
for %%a in (gfx1010 gfx1012 gfx1030 gfx1031 gfx1032 gfx1034 gfx1100 gfx1101 gfx1102 gfx1200 gfx1201) do ( "%HIP_PATH%\lib\llvm\bin\clang++.exe" -x hip --cuda-device-only -O3 -std=c++17 --offload-arch=%%a --rocm-path="%HIP_PATH%" -DTLM_HIP -mno-wavefrontsize64 -IC:/dev/tierlm-rebuild/engine/kernels -IC:/dev/tierlm-rebuild/engine -c cc.cu -o cc_%%a.o > cc_%%a.txt 2>&1 && echo %%a ok || echo %%a FAILED )
