@echo off
rem builds and runs ramx_bus.cu (or ramx_bus2.cu: third word 2) on an NVIDIA card (RTX 50 build). Uses the graphics card for about 20 seconds.
rem ramx_bus.bat OUTDIR [build|run|all] [2]
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
if not "%~2"=="run" nvcc -O3 -std=c++17 -arch=sm_120 "%~dp0ramx_bus%~3.cu" -o ramx_bus%~3.exe || exit /b 1
if not "%~2"=="build" .\ramx_bus%~3.exe
