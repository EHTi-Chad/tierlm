@echo off
rem Updates C:\dev\tierlm-rebuild from the bundle, builds the server, puts it in C:\dev\tierlm-preview and restarts the
rem preview. Stops only tierlm servers started from C:\dev. Keeps the preview's settings and start file.
setlocal
set "SRC=C:\dev\tierlm-rebuild"
set "OUT=C:\dev\tierlm-preview"
set "LOG=C:\dev\referee\results\update-preview.log"
echo Updating the preview... > "%LOG%"
echo Getting the code...
git -C "%SRC%" fetch "%~dp0tierlm-rebuild.bundle" "+refs/heads/rebuild:refs/remotes/bundle/rebuild" >> "%LOG%" 2>&1 || goto fail
git -C "%SRC%" checkout --detach refs/remotes/bundle/rebuild >> "%LOG%" 2>&1 || goto fail
git -C "%SRC%" log --oneline -1 >> "%LOG%"
set "BDIR="
for %%v in (12.8 12.9) do if exist "%SRC%\build-gate-cu%%v\build.ninja" set "BDIR=%SRC%\build-gate-cu%%v" & set "CUDA_VER=%%v"
if not defined BDIR goto fail
set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%CUDA_VER%"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\upd-vs.txt" 2>nul
set "VSDIR="
set /p VSDIR=<"%TEMP%\upd-vs.txt"
if not defined VSDIR goto fail
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=%CUDA_ROOT%\bin;%PATH%"
powershell -NoProfile -Command "Get-Process tierlm-server -ErrorAction SilentlyContinue | Where-Object { $_.Path -like 'C:\dev\*' } | Stop-Process -Force" >> "%LOG%" 2>&1
echo Building...
cmake --build "%BDIR%" --target tierlm-server >> "%LOG%" 2>&1 || goto fail
copy /y "%BDIR%\tierlm-server.exe" "%OUT%\tierlm-server.exe" >> "%LOG%" 2>&1 || goto fail
robocopy "%SRC%\web" "%OUT%\web" /E /NFL /NDL /NJH /NJS /NP >nul
echo DONE >> "%LOG%"
start "tierlm preview" "%OUT%\start-tierlm-preview.bat"
exit /b 0
:fail
echo FAILED >> "%LOG%"
echo The update failed: see %LOG%
start "tierlm preview" "%OUT%\start-tierlm-preview.bat"
pause
exit /b 1
