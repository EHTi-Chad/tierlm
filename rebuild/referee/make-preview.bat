@echo off
rem Builds a tierlm PREVIEW with the new ggml-free Qwen4 step into C:\dev\tierlm-preview, from the referee's checkout
rem (C:\dev\tierlm-rebuild) and its build folder. Never touches C:\tierlm (only reads tierlm-settings.json from it, so
rem the preview finds your models folder). Run gate.bat or gate-short.bat first: this reuses their build.
rem Takes about 5-15 minutes. Then double-click C:\dev\tierlm-preview\start-tierlm-preview.bat.
setlocal
set "SRC=C:\dev\tierlm-rebuild"
set "OUT=C:\dev\tierlm-preview"
set "BDIR="
for %%v in (12.8 12.9) do if exist "%SRC%\build-gate-cu%%v\build.ninja" set "BDIR=%SRC%\build-gate-cu%%v" & set "CUDA_VER=%%v"
if not defined BDIR ( echo No referee build in %SRC%: run C:\dev\referee\gate-short.bat first. & pause & exit /b 1 )
set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%CUDA_VER%"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\preview-vs.txt" 2>nul
set "VSDIR="
set /p VSDIR=<"%TEMP%\preview-vs.txt"
if not defined VSDIR ( echo Visual Studio 2022 not found. & pause & exit /b 1 )
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=%CUDA_ROOT%\bin;%PATH%"
echo Building the preview in %BDIR% (CUDA %CUDA_VER%)...
cmake -S "%SRC%" -B "%BDIR%" -DTIERLM_Q4X_ENGINE=ON >nul || goto fail
cmake --build "%BDIR%" --target tierlm-server tierlm-run tierlm-devices || goto fail
findstr /c:"TIERLM_Q4X_ENGINE:BOOL=ON" "%BDIR%\CMakeCache.txt" >nul || ( echo This build has no new Qwen4 step. & goto fail )
if not exist "%OUT%" mkdir "%OUT%"
for %%t in (server run devices) do copy /y "%BDIR%\tierlm-%%t.exe" "%OUT%\" >nul || goto fail
if exist "%BDIR%\ggml*.dll" copy /y "%BDIR%\ggml*.dll" "%OUT%\" >nul
if exist "%BDIR%\bin\ggml*.dll" copy /y "%BDIR%\bin\ggml*.dll" "%OUT%\" >nul
for %%f in ("%CUDA_ROOT%\bin\cudart64_*.dll" "%CUDA_ROOT%\bin\cublas64_*.dll" "%CUDA_ROOT%\bin\cublasLt64_*.dll") do copy /y "%%~f" "%OUT%\" >nul
robocopy "%SRC%\web" "%OUT%\web" /E /NFL /NDL /NJH /NJS /NP >nul
if not exist "%OUT%\tierlm-settings.json" if exist "C:\tierlm\tierlm-settings.json" copy /y "C:\tierlm\tierlm-settings.json" "%OUT%\" >nul
(
  echo @echo off
  echo rem tierlm PREVIEW: the new ggml-free engine for Qwen4 ^(qwen4exp^) models. Other models run as in tierlm today.
  echo rem Runs on port 8041, so it can't clash with your normal tierlm on 8040. Close this window to stop it.
  echo setlocal
  echo cd /d "%%~dp0"
  echo set "TIERLM_ENGINE=2"
  echo set "TIERLM_Q4X_Q8S=0"
  echo echo.
  echo echo  tierlm PREVIEW with the new engine. Your browser opens http://127.0.0.1:8041 in a few seconds.
  echo echo  Load NVIDIA's NVFP4 Qwen4 file. The window shows "engine: replies run the ggml-free qwen4exp step" when it's on.
  echo echo.
  echo start "" /b cmd /c "ping -n 4 127.0.0.1 >nul & start http://127.0.0.1:8041"
  echo tierlm-server.exe --web web --port 8041
  echo pause
) > "%OUT%\start-tierlm-preview.bat"
echo.
echo Preview ready: double-click %OUT%\start-tierlm-preview.bat
pause
exit /b 0
:fail
echo.
echo The preview build failed: the messages above say why.
pause
exit /b 1
