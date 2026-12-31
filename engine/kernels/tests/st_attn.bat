@echo off
rem builds st_attn.cu for an NVIDIA card (RTX 50 build). st_attn.bat OUTDIR [EXE name] (more nvcc flags: set NVFLAGS=-DREPS=10 first). Running it uses the graphics card for a few seconds.
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
set "EXE=%~2"
if "%EXE%"=="" set "EXE=st_attn"
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 %NVFLAGS% "%~dp0st_attn.cu" -o %EXE%.exe || exit /b 1
