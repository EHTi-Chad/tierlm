@echo off
rem sass.bat OUTDIR: the new kernels' machine code as text (OUTDIR\gdn2.sass), to count instructions. No card used.
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -I"C:\dev\tierlm-rebuild\engine\kernels" -cubin "C:\dev\tierlm-rebuild\engine\kernels\tests\gdn2_gpu.cu" -o gdn2.cubin 2>nul || exit /b 1
cuobjdump -sass gdn2.cubin > gdn2.sass
