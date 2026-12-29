@echo off
rem builds and runs replies1_gpu.cu on an NVIDIA card (RTX 50 build). Uses the graphics card for about a minute. replies1_gpu.bat OUTDIR [build ^| repeats seed]
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -I"%~dp0.." "%~dp0replies1_gpu.cu" -o replies1_gpu.exe || exit /b 1
if "%2"=="build" exit /b 0
.\replies1_gpu.exe %2 %3 %4
