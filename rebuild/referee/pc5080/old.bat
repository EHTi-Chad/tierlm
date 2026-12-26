@echo off
rem old.bat SM: old-card-test.bat with fewer jobs at once
set "NoDefaultCurrentDirectoryInExePath="
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d C:\dev\tierlm-rebuild
cmake -S . -B build-sm%1-test -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON -DTIERLM_VULKAN=OFF -DTIERLM_PORTABLE=ON -DTIERLM_Q4X_ENGINE=ON -DTIERLM_Q4X_DEV_TYPES=OFF -DCMAKE_CUDA_ARCHITECTURES=%1 || exit /b 1
cmake --build build-sm%1-test --target tierlm-server tierlm-logits -j 3 || exit /b 1
