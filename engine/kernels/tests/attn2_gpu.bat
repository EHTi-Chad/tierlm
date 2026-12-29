@echo off
rem builds and runs attn2_gpu.cu on an NVIDIA card (RTX 50 build). Uses the graphics card. attn2_gpu.bat OUTDIR [EXENAME [nvcc flags, quoted] [POS0 ...]]
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
set "EXE=%~2"
if "%EXE%"=="" set "EXE=attn2_gpu"
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 %~3 "%~dp0attn2_gpu.cu" -o %EXE%.exe || exit /b 1
if "%NORUN%"=="1" exit /b 0
.\%EXE%.exe %4 %5 %6 %7 %8
