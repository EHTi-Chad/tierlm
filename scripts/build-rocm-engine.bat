@echo off
rem ==================================================================================================================
rem  tierlm for AMD on Windows with the new ggml-free Qwen4 step (TIERLM_ENGINE=2 at run time): one build tree, with
rem  ggml's AMD engine built in (not the separate ggml-hip.dll of the release zip) and engine\families\qwen4exp built
rem  as HIP for RDNA1 to RDNA4 (RX 5000 to 9000, the list ALL below). For testing on an AMD
rem  card; releases are still made by scripts\package-windows.bat VERSION rocm.
rem
rem    scripts\build-rocm-engine.bat                 every RDNA3/RDNA4 target
rem    scripts\build-rocm-engine.bat gfx1101         one card's (faster): rocminfo / hipInfo shows its gfx name
rem
rem  The compiler, either:
rem    AMD's HIP SDK for Windows (its installer sets HIP_PATH, e.g. C:\Program Files\AMD\ROCm\6.4\). RDNA4 needs a HIP
rem      SDK new enough to know gfx1200/gfx1201.
rem    ROCm 10 from AMD's Python packages (scripts\install-rocm.bat; set TIERLM_ROCM=C:\rocm-sdk), as the release uses.
rem      TIERLM_ROCM wins when both are set.
rem  Also needs cmake 3.24+ and ninja on PATH. Output: build-rocm-engine\tierlm-server.exe etc. Run with
rem      set TIERLM_ENGINE=2
rem  (unset, 0 or 1: the old engine, unchanged). Then rebuild\referee\gate.bat's candidates or tierlm-run as usual.
rem ==================================================================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0.."
set "ALL=gfx1010;gfx1012;gfx1030;gfx1031;gfx1032;gfx1034;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"
set "TARGETS=%~1"
rem (none named: RX 7000 and 9000, as before; name an RX 5000 or 6000 card's to build for it, ggml's part for it is untried here)
if "%TARGETS%"=="" set "TARGETS=gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"
set "BDIR=build-rocm-engine"

rem ---- which ROCm ----
if defined TIERLM_ROCM (
  if not exist "%TIERLM_ROCM%\Scripts\activate.bat" ( echo No ROCm Python environment in "%TIERLM_ROCM%" ^(scripts\install-rocm.bat^). & exit /b 1 )
  call "%TIERLM_ROCM%\Scripts\activate.bat"
  for /f "usebackq delims=" %%i in (`rocm-sdk path --root`) do set "HIP_PATH=%%i"
  if not defined HIP_PATH ( echo rocm-sdk did not say where ROCm is. & exit /b 1 )
  set "LLVM_BIN=!HIP_PATH!\lib\llvm\bin"
  set "HIP_DEVICE_LIB_PATH=!HIP_PATH!\lib\llvm\amdgcn\bitcode"
  set "KIND=ROCm Python packages in %TIERLM_ROCM%"
) else if defined HIP_PATH (
  if "!HIP_PATH:~-1!"=="\" set "HIP_PATH=!HIP_PATH:~0,-1!"
  set "LLVM_BIN=!HIP_PATH!\bin"
  if exist "!HIP_PATH!\lib\llvm\bin\clang++.exe" set "LLVM_BIN=!HIP_PATH!\lib\llvm\bin"
  if exist "!HIP_PATH!\amdgcn\bitcode" set "HIP_DEVICE_LIB_PATH=!HIP_PATH!\amdgcn\bitcode"
  if exist "!HIP_PATH!\lib\llvm\amdgcn\bitcode" set "HIP_DEVICE_LIB_PATH=!HIP_PATH!\lib\llvm\amdgcn\bitcode"
  set "KIND=HIP SDK"
) else (
  echo No ROCm found: install AMD's HIP SDK ^(sets HIP_PATH^) or run scripts\install-rocm.bat and set TIERLM_ROCM.
  exit /b 1
)
if not exist "%LLVM_BIN%\clang++.exe" ( echo ROCm's clang++.exe is not in "%LLVM_BIN%". & exit /b 1 )
where cmake >nul 2>nul || ( echo cmake is not on PATH. & exit /b 1 )
where ninja >nul 2>nul || ( echo ninja is not on PATH. & exit /b 1 )
set "HIP_PLATFORM=amd"
set "PATH=%LLVM_BIN%;%HIP_PATH%\bin;%PATH%"

rem ---- the new step's targets: the RDNA1 to RDNA4 ones asked for (another card still gets ggml's AMD engine) ----
set "Q4X_ARCHS="
for %%a in (%TARGETS:;= %) do for %%b in (%ALL:;= %) do if /i "%%a"=="%%b" (
  if defined Q4X_ARCHS ( set "Q4X_ARCHS=!Q4X_ARCHS!;%%a" ) else ( set "Q4X_ARCHS=%%a" )
)
set "Q4X=ON"
if not defined Q4X_ARCHS (
  echo The new Qwen4 step covers %ALL% only: building %TARGETS% without it.
  set "Q4X=OFF"
  set "Q4X_ARCHS=%ALL%"
)
echo == tierlm for AMD (%KIND%: %HIP_PATH%), targets %TARGETS%, new Qwen4 step %Q4X% (%Q4X_ARCHS%) ==

rem CMake wants forward slashes. OpenMP is off: ROCm's clang on Windows ships no OpenMP runtime (ggml's own threads).
set "HP=%HIP_PATH:\=/%"
set "LB=%LLVM_BIN:\=/%"
cmake -S . -B "%BDIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_HIP=ON "-DTIERLM_Q4X_ENGINE=%Q4X%" ^
  "-DTIERLM_Q4X_HIP_ARCHS=%Q4X_ARCHS%" "-DAMDGPU_TARGETS=%TARGETS%" "-DGPU_TARGETS=%TARGETS%" "-DCMAKE_HIP_ARCHITECTURES=%TARGETS%" ^
  "-DCMAKE_PREFIX_PATH=%HP%" "-DHIP_PATH=%HP%" "-DCMAKE_C_COMPILER=%LB%/clang.exe" "-DCMAKE_CXX_COMPILER=%LB%/clang++.exe" ^
  "-DCMAKE_HIP_COMPILER=%LB%/clang++.exe" -DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types -DTIERLM_OPENMP=OFF ^
  -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF || exit /b 1
cmake --build "%BDIR%" --target tierlm-server tierlm-run tierlm-logits tierlm-bench tierlm-devices || exit /b 1

rem ---- AMD's runtime: the HIP SDK's comes with the Adrenalin driver; the Python packages' is copied next to the
rem      programs (amdhip64, rocBLAS and their kernel packs), as the release does ----
if defined TIERLM_ROCM (
  powershell -NoProfile -ExecutionPolicy Bypass -File scripts\collect-rocm.ps1 -Rocm "%TIERLM_ROCM%" -Out "%BDIR%" || exit /b 1
  echo AMD's maths libraries are in %BDIR%\rocm\bin: put it on PATH before running ^(set "PATH=%CD%\%BDIR%\rocm\bin;%%PATH%%"^).
) else (
  echo rocBLAS / hipBLAS come from the HIP SDK: keep "%HIP_PATH%\bin" on PATH when running.
)
"%BDIR%\tierlm-devices.exe"
echo Done: %BDIR%\tierlm-server.exe. The new step: set TIERLM_ENGINE=2
exit /b 0
