@echo off
rem builds and runs nv4_gpu.cu (native NVFP4 on an RTX 50). Uses the graphics card for a few seconds. nv4_gpu.bat OUTDIR
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -gencode arch=compute_120a,code=sm_120a -c "%~dp0..\gemm_nv4.cu" -o nv4.obj || exit /b 1
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 "%~dp0nv4_gpu.cu" nv4.obj -o nv4_gpu.exe || exit /b 1
.\nv4_gpu.exe
