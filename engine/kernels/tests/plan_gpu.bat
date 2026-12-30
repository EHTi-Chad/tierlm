@echo off
rem builds and runs plan_gpu.cu on an NVIDIA card (RTX 50 build). Uses the graphics card for some seconds. plan_gpu.bat OUTDIR [build ^| rounds seed]
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cd /d "%~1" || exit /b 1
rem the router itself with the new plan: its text from router.cuh, one call changed (so it is always today's router)
python -c "s=open(r'%~dp0..\router.cuh',encoding='utf-8').read(); a=s.index('template <int T, int PER = kRxPer, bool V4'); b=s.index('#define TLM_HAS_ROUTER_X'); t=s[a:b]; assert t.count('router_plan<TK>(')==1; open('router_xf.inc','w',encoding='utf-8').write(t.replace('router_plan<TK>(','router_plan_fast<TK>(').replace('k_router_x(','k_router_xf('))" || exit /b 1
nvcc -O3 -std=c++17 --expt-relaxed-constexpr -arch=sm_120 -I. -I"%~dp0.." "%~dp0plan_gpu.cu" -o plan_gpu.exe || exit /b 1
if "%2"=="build" exit /b 0
.\plan_gpu.exe %2 %3
