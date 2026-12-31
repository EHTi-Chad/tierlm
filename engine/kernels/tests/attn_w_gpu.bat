@echo off
rem builds and runs attn_w_gpu.cu on an NVIDIA card (RTX 50 build). Uses the graphics card. attn_w_gpu.bat OUTDIR [EXENAME [nvcc flags, quoted] [L [PARTS]]]
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
set "EXE=%~2"
if "%EXE%"=="" set "EXE=attn_w_gpu"
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 %~3 "%~dp0attn_w_gpu.cu" -o %EXE%.exe || exit /b 1
if "%NORUN%"=="1" exit /b 0
.\%EXE%.exe %4 %5 %6 %7 %8
