@echo off
rem amd-probe: build probe.exe for one AMD card family (default gfx1036, the 5080 PC's built-in Radeon):  build.bat [gfxNNNN] [probe or mem]
setlocal
cd /d "%~dp0"
set "ARCH=%~1"
if "%ARCH%"=="" set "ARCH=gfx1036"
set "SRC=%~2"
if "%SRC%"=="" set "SRC=probe"
for /f "usebackq delims=" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if not defined TIERLM_ROCM set "TIERLM_ROCM=C:\rocm-sdk"
call "%TIERLM_ROCM%\Scripts\activate.bat"
for /f "usebackq delims=" %%i in (`rocm-sdk path --root`) do set "HIP_PATH=%%i"
set "HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode"
set "PATH=%HIP_PATH%\lib\llvm\bin;%HIP_PATH%\bin;%PATH%"
clang++ -x hip --offload-arch=%ARCH% "--rocm-path=%HIP_PATH%" "--hip-path=%HIP_PATH%" -O2 -std=c++17 -I"%HIP_PATH%\include" %SRC%.cu -o %SRC%-%ARCH%.exe -L"%HIP_PATH%\lib" -lamdhip64 -ldxgi || exit /b 1
echo built %SRC%-%ARCH%.exe; run it with "%HIP_PATH%\bin" in the PATH
echo %HIP_PATH%\bin> hip-bin.txt
