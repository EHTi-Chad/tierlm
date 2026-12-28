@echo off
rem Short guessing runs to find which setting crashes. Uses the build prof.bat made; writes to results\diag-<time>.
setlocal
set "REF=C:\dev\referee"
set "SRC=C:\dev\tierlm-rebuild"
set "MODEL=G:\Models\nvidia\Qwen4-35B-A3B-NVFP4\nvidia-Qwen4-35B.NVFP4.gguf"
set "BDIR="
for %%v in (12.8 12.9) do if exist "%SRC%\build-gate-cu%%v\build.ninja" set "BDIR=%SRC%\build-gate-cu%%v" & set "CUDA_VER=%%v"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%CUDA_VER%\bin;%BDIR%;%BDIR%\bin;%PATH%"
set "LOGITS=%BDIR%\tierlm-logits.exe"
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HHmmss"') do set "STAMP=%%t"
set "RES=%REF%\results\diag-%STAMP%"
mkdir "%RES%" 2>nul
set "TIERLM_ENGINE=2"
set "TIERLM_Q4X_ACCEPT=1"
set "P=1 2 3 4 5 6 7 8 9 10"

call :run 1-commit0   "TIERLM_Q4X_COMMIT_ALL0=1"
call :run 2-embd0     "TIERLM_Q4X_EMBD_CARD=0"
call :run 3-hc0       "TIERLM_Q4X_HC_FUSED=0"
call :run 4-gdnmid0   "TIERLM_Q4X_GDN_MID=0"
call :run 5-shmx0     "TIERLM_Q4X_SHARED_MX=0"
call :run 6-allold    "TIERLM_Q4X_COMMIT_ALL0=1" "TIERLM_Q4X_EMBD_CARD=0" "TIERLM_Q4X_HC_FUSED=0" "TIERLM_Q4X_GDN_MID=0" "TIERLM_Q4X_SHARED_MX=0"
echo done > "%RES%\done.txt"
exit /b 0

:run
setlocal
set "NAME=%~1"
shift
:a
if "%~1"=="" goto go
set "%~1"
shift
goto a
:go
echo %NAME%...
"%LOGITS%" "%MODEL%" --gen-spec 256 %P% > "%RES%\%NAME%-out.txt" 2> "%RES%\%NAME%-err.txt"
echo exit %ERRORLEVEL% >> "%RES%\%NAME%-err.txt"
endlocal
exit /b 0
