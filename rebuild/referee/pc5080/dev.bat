@echo off
rem quick build for this PC's card only (RTX 50, few weight types), in build-dev: dev.bat TARGETS. Never for a zip.
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d C:\dev\tierlm-rebuild
if not exist build-dev\build.ninja cmake -G Ninja -B build-dev -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON -DTIERLM_PORTABLE=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DTIERLM_Q4X_DEV_TYPES=ON -DTIERLM_VERSION=0.9.13-dev || exit /b 1
cd build-dev
ninja -k 0 -j 6 %*
