@echo off
rem builds study_gpu.cu into a folder: study.bat OUTDIR, then OUTDIR\study_gpu.exe (under a minute on the card)
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 "%~dp0study_gpu.cu" -o study_gpu.exe
