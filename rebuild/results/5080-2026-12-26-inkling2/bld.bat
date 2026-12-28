@echo off
rem bld.bat TARGETS: the quick build with Inkling 2's weight types only (in dev.bat's folder: cmake -B build-dev -DTIERLM_Q4X_DEV_TYPES=ON afterwards)
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d C:\dev\tierlm-rebuild
cmake -B build-dev -DTIERLM_Q4X_DEV_TYPES=inkling >nul || exit /b 1
cd build-dev
ninja -k 0 -j 6 %*
