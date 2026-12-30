@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d C:\dev\referee\replies-kern
for %%a in (75 86 89 120) do ( nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_%%a -Xptxas -v -IC:/dev/tierlm-rebuild/engine/kernels -c cc.cu -o cc_%%a.obj > cc_%%a.txt 2>&1 && echo sm_%%a ok || echo sm_%%a FAILED )
