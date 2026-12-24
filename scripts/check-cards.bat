@echo off
rem Does the new engine compile for every card in scope? No graphics card is used, nothing is packaged.
rem     scripts\check-cards.bat nvidia     CUDA 12.9: RTX 20, 30, 40, 50 (sm_75, 86, 89, 120), the engine library
rem     scripts\check-cards.bat amd        ROCm: RX 5000 to 9000 (11 targets), the engine library, then the whole server
rem                                        for the RX 9070 family (the only one whose library package is installed)
rem Build folders: build-check-nvidia, build-check-amd, build-check-amd-app. Needs what package-preview*.bat need.
setlocal EnableDelayedExpansion
cd /d "%~dp0.."
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
set "VSTXT=%TEMP%\check-cards-%~1.txt"
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VSTXT%" 2>nul
set /p VSDIR=<"%VSTXT%"
if not defined VSDIR ( echo Visual Studio 2022 not found. & exit /b 1 )
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if /i "%~1"=="nvidia" goto nvidia
if /i "%~1"=="amd" goto amd
echo usage: scripts\check-cards.bat nvidia ^| amd & exit /b 1

:nvidia
set "CUDA_ROOT=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if not exist "%CUDA_ROOT%\bin\nvcc.exe" ( echo CUDA 12.9 not found. & exit /b 1 )
set "PATH=%CUDA_ROOT%\bin;%PATH%"
cmake -S . -B build-check-nvidia -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON -DTIERLM_VULKAN=OFF -DTIERLM_Q4X_ENGINE=ON "-DCMAKE_CUDA_ARCHITECTURES=75;86;89;120" || exit /b 1
cmake --build build-check-nvidia --target tlm_qwen4exp || ( echo check-cards: NVIDIA FAILED & exit /b 1 )
echo check-cards: NVIDIA ok ^(sm_75, 86, 89, 120^)
exit /b 0

:amd
if not defined TIERLM_ROCM set "TIERLM_ROCM=C:\rocm-sdk"
if not exist "%TIERLM_ROCM%\Scripts\activate.bat" ( echo No ROCm in "%TIERLM_ROCM%" ^(scripts\install-rocm.bat^). & exit /b 1 )
call "%TIERLM_ROCM%\Scripts\activate.bat"
set "HIP_PATH="
for /f "usebackq delims=" %%i in (`rocm-sdk path --root`) do set "HIP_PATH=%%i"
if not defined HIP_PATH ( echo rocm-sdk did not say where ROCm is. & exit /b 1 )
set "LB=%HIP_PATH%\lib\llvm\bin"
set "HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode"
set "HIP_PLATFORM=amd"
set "PATH=%LB%;%HIP_PATH%\bin;%PATH%"
set "HP=%HIP_PATH:\=/%"
set "LB=%LB:\=/%"
set "ALL=gfx1010;gfx1012;gfx1030;gfx1031;gfx1032;gfx1034;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"
call :amdconf build-check-amd "%ALL%" || exit /b 1
cmake --build build-check-amd --target tlm_q4x_check || ( echo check-cards: AMD engine FAILED & exit /b 1 )
echo check-cards: AMD engine ok ^(%ALL%^)
call :amdconf build-check-amd-app "gfx1201" || exit /b 1
cmake --build build-check-amd-app --target tierlm-server || ( echo check-cards: AMD app FAILED & exit /b 1 )
echo check-cards: AMD app ok ^(gfx1201^)
exit /b 0

:amdconf
cmake -S . -B %1 -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_PORTABLE=ON -DTIERLM_CUDA=OFF -DTIERLM_VULKAN=OFF -DGGML_HIP=ON -DTIERLM_Q4X_ENGINE=ON ^
  -DTIERLM_OPENMP=OFF "-DTIERLM_Q4X_HIP_ARCHS=%~2" -DAMDGPU_TARGETS=gfx1201 -DGPU_TARGETS=gfx1201 -DCMAKE_HIP_ARCHITECTURES=gfx1201 ^
  "-DCMAKE_PREFIX_PATH=%HP%" "-DHIP_PATH=%HP%" "-DCMAKE_C_COMPILER=%LB%/clang.exe" "-DCMAKE_CXX_COMPILER=%LB%/clang++.exe" "-DCMAKE_HIP_COMPILER=%LB%/clang++.exe" ^
  -DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF
exit /b %ERRORLEVEL%
