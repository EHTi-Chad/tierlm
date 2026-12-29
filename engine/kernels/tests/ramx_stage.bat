@echo off
rem builds and runs ramx_stage.cu on an NVIDIA card (RTX 50 build). Uses the graphics card for about 40 seconds.
rem ramx_stage.bat OUTDIR [build|run|all]
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
if not "%~2"=="run" nvcc -O3 -std=c++17 -arch=sm_120 "%~dp0ramx_stage.cu" -o ramx_stage.exe || exit /b 1
if not "%~2"=="build" .\ramx_stage.exe
