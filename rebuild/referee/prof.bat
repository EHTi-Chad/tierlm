@echo off
rem Speed profile of the new ggml-free Qwen4 step on this PC. Updates C:\dev\tierlm-rebuild from the bundle, builds
rem (TIERLM_Q4X_ENGINE on), refreshes the preview in C:\dev\tierlm-preview, then runs three timed runs on NVIDIA's NVFP4
rem file and writes every table to C:\dev\referee\results\prof-<date>-<time>\. Never touches C:\tierlm.
rem Close other programs that use the graphics card first. Takes about 10-20 minutes.
setlocal
set "REF=C:\dev\referee"
set "SRC=C:\dev\tierlm-rebuild"
set "OUT=C:\dev\tierlm-preview"
set "BUNDLE=%REF%\tierlm-rebuild.bundle"
set "MODEL=G:\Models\nvidia\Qwen4-35B-A3B-NVFP4\nvidia-Qwen4-35B.NVFP4.gguf"
set "DFL=G:\Models\nvidia\Qwen4-35B-A3B-NVFP4\DFlash2"
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HHmmss"') do set "STAMP=%%t"
set "RES=%REF%\results\prof-%STAMP%"
mkdir "%RES%" 2>nul

echo Updating %SRC% from the bundle...
git -C "%SRC%" fetch "%BUNDLE%" "+refs/heads/rebuild:refs/remotes/bundle/rebuild" > "%RES%\build.log" 2>&1 || goto fail
git -C "%SRC%" checkout --detach refs/remotes/bundle/rebuild >> "%RES%\build.log" 2>&1 || goto fail
git -C "%SRC%" log --oneline -1 > "%RES%\commit.txt"

set "BDIR="
for %%v in (12.8 12.9) do if exist "%SRC%\build-gate-cu%%v\build.ninja" set "BDIR=%SRC%\build-gate-cu%%v" & set "CUDA_VER=%%v"
if not defined BDIR ( echo No referee build in %SRC%: run gate-short.bat first. & goto fail )
set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%CUDA_VER%"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\prof-vs.txt" 2>nul
set "VSDIR="
set /p VSDIR=<"%TEMP%\prof-vs.txt"
if not defined VSDIR ( echo Visual Studio 2022 not found. & goto fail )
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=%CUDA_ROOT%\bin;%PATH%"

echo Building in %BDIR% (CUDA %CUDA_VER%)...
cmake -S "%SRC%" -B "%BDIR%" -DTIERLM_Q4X_ENGINE=ON >> "%RES%\build.log" 2>&1 || goto fail
cmake --build "%BDIR%" --target tierlm-server tierlm-run tierlm-devices tierlm-logits >> "%RES%\build.log" 2>&1 || goto fail
findstr /c:"TIERLM_Q4X_ENGINE:BOOL=ON" "%BDIR%\CMakeCache.txt" >nul || ( echo This build has no new Qwen4 step. & goto fail )
for %%t in (server run devices) do copy /y "%BDIR%\tierlm-%%t.exe" "%OUT%\" >nul
robocopy "%SRC%\web" "%OUT%\web" /E /NFL /NDL /NJH /NJS /NP >nul
set "PATH=%BDIR%;%BDIR%\bin;%PATH%"
set "LOGITS=%BDIR%\tierlm-logits.exe"
set "PROMPT=1 2 3 4 5 6 7 8 9 10"
set "TIERLM_ENGINE=2"
set "TIERLM_Q4X_PROF=32"
call :run plain-default    --gen
call :run plain-nopdl      --gen "TIERLM_ENGINE_PDL=0"
call :run dflash-v32k      --gen-spec "TIERLM_Q4X_ACCEPT=1" "TIERLM_Q4X_DFL_PROF=2" "TIERLM_Q4X_DRAFT_VOCAB=32768"
call :run dflash-noplan    --gen-spec "TIERLM_Q4X_ACCEPT=1" "TIERLM_Q4X_DFL_PROF=2" "TIERLM_Q4X_DRAFT_VOCAB=32768" "TIERLM_Q4X_PLAN=0"
call :run dflash-nopdl     --gen-spec "TIERLM_Q4X_ACCEPT=1" "TIERLM_Q4X_DFL_PROF=2" "TIERLM_Q4X_DRAFT_VOCAB=32768" "TIERLM_ENGINE_PDL=0"
call :run dflash-split128  --gen-spec "TIERLM_Q4X_ACCEPT=1" "TIERLM_Q4X_DFL_PROF=2" "TIERLM_Q4X_DRAFT_VOCAB=32768" "TIERLM_Q4X_ATT_SPLIT=128"
call :run dflash-nogdnmid  --gen-spec "TIERLM_Q4X_ACCEPT=1" "TIERLM_Q4X_DFL_PROF=2" "TIERLM_Q4X_DRAFT_VOCAB=32768" "TIERLM_Q4X_GDN_MID=0"
echo.
echo Done. The tables are in %RES%
echo The preview in %OUT% has the new build too.
echo done > "%RES%\done.txt"
pause
exit /b 0

:run
setlocal
set "NAME=%~1"
set "MODE=%~2"
shift
shift
:a
if "%~1"=="" goto go
set "%~1"
shift
goto a
:go
echo %NAME%...
set "N=256"
if "%MODE%"=="--gen-spec" set "N=512"
"%LOGITS%" "%MODEL%" %MODE% %N% %PROMPT% > "%RES%\%NAME%-out.txt" 2> "%RES%\%NAME%.txt"
echo exit %ERRORLEVEL% >> "%RES%\%NAME%.txt"
endlocal
exit /b 0
:fail
echo.
echo Something failed: see %RES%\build.log
pause
exit /b 1
