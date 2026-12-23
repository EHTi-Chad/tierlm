@echo off
cd /d C:\dev\tierlm-rebuild
set "VSCMD_SKIP_SENDTELEMETRY=1"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\mk-vs.txt"
set /p VSDIR=<"%TEMP%\mk-vs.txt"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cmake --build build-gate-cu12.9 --target tierlm-server tierlm-logits || exit /b 1
echo BUILD OK
