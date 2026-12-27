@echo off
rem The release zip on the 5090 PC: C:\dev\referee\release-zip.bat 0.9.13
setlocal
set "VSDIR="
"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\relzip-vs.txt"
set /p VSDIR=<"%TEMP%\relzip-vs.txt"
if not defined VSDIR ( echo Visual Studio 2022 not found. & exit /b 1 )
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "CUDA_PATH=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
set "PATH=%CUDA_PATH%\bin;%PATH%"
call C:\dev\tierlm-rebuild\scripts\package-windows.bat %1
exit /b %ERRORLEVEL%
