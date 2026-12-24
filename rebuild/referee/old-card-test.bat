@echo off
rem The program with RTX 30 card code only (sm_86), to run that code on the 5090: start it with TIERLM_Q4X_TEST_CC=8. The first start is slow (the driver compiles it).
cd /d C:\dev\tierlm-rebuild
set "VSCMD_SKIP_SENDTELEMETRY=1"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\mk-vs.txt"
set /p VSDIR=<"%TEMP%\mk-vs.txt"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cmake -S . -B build-sm86-test -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON -DTIERLM_VULKAN=OFF -DTIERLM_PORTABLE=ON -DTIERLM_Q4X_ENGINE=ON -DCMAKE_CUDA_ARCHITECTURES=86 || exit /b 1
cmake --build build-sm86-test --target tierlm-server tierlm-logits || exit /b 1
echo BUILD OK
