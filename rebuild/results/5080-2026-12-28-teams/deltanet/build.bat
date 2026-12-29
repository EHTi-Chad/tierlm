@echo off
rem build.bat SRC OUT.exe: compiles one standalone kernel test for the RTX 50 (no card used). More nvcc flags: in the variable EXTRA (cmd splits arguments at "=")
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -I"C:\dev\tierlm-rebuild\engine\kernels" %EXTRA% "%~1" -o "%~2"
