@echo off
rem hipst.bat ARCH: gemm_st's test for one AMD card: compiled, and its machine code in C:\dev\referee\st
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
call C:\rocm-sdk\Scripts\activate.bat
for /f "usebackq delims=" %%i in (`rocm-sdk path --root`) do set "HIP_PATH=%%i"
set "HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode"
set "HIP_PLATFORM=amd"
cd /d C:\dev\referee\st
"%HIP_PATH%\lib\llvm\bin\clang++.exe" -x hip -std=c++17 -O3 -DTLM_HIP --rocm-path="%HIP_PATH%" --offload-arch=%1 --cuda-device-only -S -o st-%1.s C:\dev\tierlm-rebuild\engine\kernels\tests\st_gpu.cu || exit /b 1
echo compiled %1
