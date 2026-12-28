@echo off
rem Runs the freshly built tierlm-server (the referee build) on port 8042 with the new engine, so it can be tested
rem while the preview on 8041 is still open. Close this window to stop it.
setlocal
set "SRC=C:\dev\tierlm-rebuild"
set "BDIR="
for %%v in (12.8 12.9) do if exist "%SRC%\build-gate-cu%%v\build.ninja" set "BDIR=%SRC%\build-gate-cu%%v" & set "CUDA_VER=%%v"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%CUDA_VER%\bin;%BDIR%;%BDIR%\bin;%PATH%"
set "TIERLM_ENGINE=2"
set "TIERLM_Q4X_TC=1"
cd /d "C:\dev\tierlm-preview"
"%BDIR%\tierlm-server.exe" --web "%SRC%\web" --port 8046 > "C:\dev\referee\results\app-test-8046.log" 2>&1
pause
