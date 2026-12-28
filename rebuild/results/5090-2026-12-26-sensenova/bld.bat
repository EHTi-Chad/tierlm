@echo off
rem bld.bat BUILDDIR [cmake -D options] -- TARGETS : quick build on the 5090 PC
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d C:\dev\tierlm-rebuild
if not "%~2"=="" cmake -S . -B %1 -DTIERLM_Q4X_DEV_TYPES=%~2 >nul || exit /b 1
cmake --build %1 --target tierlm-logits tierlm-server
