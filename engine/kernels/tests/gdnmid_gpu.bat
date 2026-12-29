@echo off
rem builds and runs gdnmid_gpu.cu on an NVIDIA card (RTX 50 build). Uses the graphics card for under a minute. gdnmid_gpu.bat OUTDIR [build ^| rounds seed]
rem gdnmid_gpu.bat OUTDIR cards: only compiles it, for RTX 20, 30, 40 and 50
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
if "%2"=="cards" (
  for %%a in (75 86 89 120) do ( nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_%%a -Xptxas -v -I"%~dp0.." -c "%~dp0gdnmid_gpu.cu" -o gdnmid_%%a.obj 2>gdnmid_%%a.txt || ( echo sm_%%a FAILED & exit /b 1 )
    echo sm_%%a ok )
  exit /b 0
)
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -I"%~dp0.." "%~dp0gdnmid_gpu.cu" -o gdnmid_gpu.exe || exit /b 1
if "%2"=="build" exit /b 0
.\gdnmid_gpu.exe %2 %3
