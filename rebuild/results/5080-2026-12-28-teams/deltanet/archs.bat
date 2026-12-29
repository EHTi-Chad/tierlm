@echo off
rem archs.bat OUTDIR: the new header compiled for RTX 20, 30, 40 and 50 (no card used)
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
for %%a in (75 86 89 120) do (
  nvcc -c -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_%%a -I"C:\dev\tierlm-rebuild\engine" -I"C:\dev\tierlm-rebuild\engine\kernels" "%~dp0archs_tu.cu" -o "%~1\archs_%%a.obj" && echo sm_%%a ok || echo sm_%%a FAILED
)
