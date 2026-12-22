@echo off
rem Builds the timing tool and runs pick-fastest.ps1 on NVIDIA's NVFP4 Qwen4 file. Called by build-test-start.bat after
rem make-preview.bat; can be run alone. The table goes to C:\dev\tierlm-preview\kernel-timings\fastest.txt.
setlocal
set "SRC=C:\dev\tierlm-rebuild"
set "OUT=C:\dev\tierlm-preview"
set "MODEL=G:\Models\nvidia\Qwen4-35B-A3B-NVFP4\nvidia-Qwen4-35B.NVFP4.gguf"
if not exist "%MODEL%" ( echo %MODEL% was not found: the new kernels stay off. & exit /b 1 )
set "BDIR="
for %%v in (12.8 12.9) do if exist "%SRC%\build-gate-cu%%v\build.ninja" set "BDIR=%SRC%\build-gate-cu%%v" & set "CUDA_VER=%%v"
if not defined BDIR ( echo No build folder in %SRC%. & exit /b 1 )
set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%CUDA_VER%"
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\pick-vs.txt" 2>nul
set "VSDIR="
set /p VSDIR=<"%TEMP%\pick-vs.txt"
if not defined VSDIR ( echo Visual Studio 2022 not found. & exit /b 1 )
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "PATH=%CUDA_ROOT%\bin;%PATH%"
cmake --build "%BDIR%" --target tierlm-logits || ( echo The timing tool did not build: the new kernels stay off. & exit /b 1 )
set "PATH=%BDIR%;%BDIR%\bin;%PATH%"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0pick-fastest.ps1" -Logits "%BDIR%\tierlm-logits.exe" -Model "%MODEL%" -Text "%~dp0human.txt" -Start "%OUT%\start-tierlm-preview.bat" -Out "%OUT%\kernel-timings"
exit /b %ERRORLEVEL%
