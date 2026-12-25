@echo off
rem Builds a portable Windows release of tierlm and zips it into dist\.
rem Run from a Visual Studio Developer Command Prompt, in the project folder, with the CUDA toolkit (12.8 or 12.9:
rem RTX 50-series needs 12.8+):
rem     scripts\package-windows.bat 0.9.13
rem For NVIDIA GeForce RTX 20, 30, 40 and 50 cards, since 0.9.13: the new ggml-free engine for the families it runs, ggml's
rem CUDA engine for the rest, and the CPU on a PC without one. No Vulkan: AMD, Intel and older NVIDIA cards stay on 0.9.12.
rem NVIDIA's CUDA runtime DLLs are bundled, so users install nothing but their normal graphics driver.
rem The two below still need the Vulkan SDK, and are not released from this branch for now:
rem     scripts\package-windows.bat 0.4.0 lite      tierlm-0.4.0-windows-lite.zip: Vulkan only, about 20 MB. Runs on
rem                                                Intel, AMD and NVIDIA GPUs (slower than CUDA on NVIDIA). Needs no CUDA toolkit to build.
rem     scripts\package-windows.bat 0.4.0 rocm      tierlm-0.4.0-windows-rocm.zip: AMD's ROCm engine (Radeon RX 6000, 7000
rem                                                and 9000, Ryzen AI Max) plus Vulkan for every other GPU, with AMD's runtime
rem                                                bundled. Needs ROCm 10 from AMD's Python packages, with the GPU kernel
rem                                                package of each card family, in TIERLM_ROCM (scripts\install-rocm.bat).
rem     scripts\package-windows.bat 0.4.0 both      full and lite
setlocal
if "%~1"=="" ( echo usage: scripts\package-windows.bat VERSION [lite^|both]   e.g. 0.4.0 both & exit /b 1 )
set "VER=%~1"
set "FLAVOR=%~2"
if "%FLAVOR%"=="" set "FLAVOR=full"
if /i "%FLAVOR%"=="vulkan" set "FLAVOR=lite"
cd /d "%~dp0.."
rem AMD card families in the ROCm build (one ggml-hip.dll holds code for each; AMD's runtime picks the card's):
rem RX 6800/6900, 6700, 6600 (RDNA2), RX 7900, 7800/7700, 7600 (RDNA3), Ryzen AI Max (RDNA3.5), RX 9060, 9070 (RDNA4)
if not defined TIERLM_ROCM_TARGETS set "TIERLM_ROCM_TARGETS=gfx1030;gfx1031;gfx1032;gfx1100;gfx1101;gfx1102;gfx1151;gfx1200;gfx1201"
if /i "%FLAVOR%"=="both" (
  call "%~f0" %VER% full || exit /b 1
  call "%~f0" %VER% lite || exit /b 1
  exit /b 0
)

rem CPU threads: OpenMP unless TIERLM_OPENMP=OFF is set (a test of ggml's thread pool, kept ready between steps).
rem Releases always use the default; set it again each time, so a test setting doesn't stay in the build folder.
set "OMP=ON"
if /i "%TIERLM_OPENMP%"=="OFF" set "OMP=OFF"
if /i not "%VER%"=="dev" set "OMP=ON"
echo CPU threads: OpenMP %OMP%
rem CUDA architectures for the full build: the cards in scope. Releases are built and tested with CUDA 12.8 or 12.9 and stop
rem here with another; a developer build (version "dev") may use CUDA 13.
rem (Worked out here, outside the bracketed block below: batch reads a whole block before running any of it.)
set "ARCHS=75;86;89;120"
rem A test build may name fewer (TIERLM_CUDA_ARCHS, e.g. "86;89;120"): quicker to build, for the cards it's tried on
if defined TIERLM_CUDA_ARCHS if /i "%VER:~-3%"=="dev" set "ARCHS=%TIERLM_CUDA_ARCHS%"
if /i not "%FLAVOR%"=="full" goto archs_done
nvcc --version | findstr /c:"release 12.8" /c:"release 12.9" >nul
if errorlevel 1 goto archs_cuda13
rem CUDA 12 accepts Visual Studio 2017-2022 only (version 17 or older): stop early with a clear message
if defined VSCMD_VER for /f "tokens=1 delims=." %%v in ("%VSCMD_VER%") do if %%v GEQ 18 (
  echo CUDA 12 needs Visual Studio 2022, but this prompt is set up for Visual Studio %VSCMD_VER%.
  echo Run this from the "x64 Native Tools Command Prompt for VS 2022", or use scripts\dev-update.bat, which picks it.
  exit /b 1
)
goto archs_done
:archs_cuda13
if /i not "%VER%"=="dev" goto archs_wrong
echo NOTE: CUDA 13 found: fine for this developer build ^(releases need CUDA 12.8 or 12.9^).
goto archs_done
:archs_wrong
echo The release build needs CUDA 12.8 or 12.9 ^(what it is tested with^). Found:
nvcc --version | findstr /c:"release"
echo Point CUDA_PATH and PATH at CUDA 12.9, or install it next to the current one.
exit /b 1
:archs_done

if /i "%FLAVOR%"=="full" (
  set "NAME=tierlm-%VER%-windows"
  set "BDIR=build-release"
  echo == Building ^(portable: a CPU engine for every x86 generation, static runtime, the new engine and CUDA for RTX 20/30/40/50^) ==
  rem CUDA architectures: 75 = RTX 20, 86 = RTX 30, 89 = RTX 40, 120 = RTX 50
  cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON -DTIERLM_VULKAN=OFF -DTIERLM_Q4X_ENGINE=ON -DTIERLM_Q4X_DEV_TYPES=OFF -DTIERLM_PORTABLE=ON "-DCMAKE_CUDA_ARCHITECTURES=%ARCHS%" -DTIERLM_OPENMP=%OMP% -DTIERLM_VERSION=%VER% || exit /b 1
) else if /i "%FLAVOR%"=="lite" (
  set "NAME=tierlm-%VER%-windows-lite"
  set "BDIR=build-release-vulkan"
  echo == Building ^(portable: a CPU engine for every x86 generation, static runtime, Vulkan only^) ==
  cmake -S . -B build-release-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_VULKAN=ON -DTIERLM_PORTABLE=ON -DTIERLM_OPENMP=%OMP% -DTIERLM_VERSION=%VER% || exit /b 1
) else if /i "%FLAVOR%"=="rocm" (
  set "NAME=tierlm-%VER%-windows-rocm"
  set "BDIR=build-release-rocm"
  echo == Building ^(portable: a CPU engine for every x86 generation, static runtime, Vulkan, then AMD's ROCm engine^) ==
  cmake -S . -B build-release-rocm -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_VULKAN=ON -DTIERLM_PORTABLE=ON -DTIERLM_OPENMP=%OMP% -DTIERLM_VERSION=%VER% || exit /b 1
) else ( echo unknown option "%FLAVOR%": leave it out, or use lite, rocm or both & exit /b 1 )
cmake --build %BDIR% || exit /b 1
if /i "%FLAVOR%"=="rocm" call :build_hip || exit /b 1

echo == Collecting files ==
set "OUT=dist\%NAME%"
rem What a person added to an earlier build of this folder (models from Get models, settings, chats, logs) is kept:
rem moved aside while the folder is rebuilt and zipped (none of it goes in the zip), then put back.
set "KEEP=dist\%NAME%-kept"
if exist "%KEEP%" ( echo An earlier build left %KEEP% ^(models, settings or chats moved aside^): move what you need back, delete it, then build again. & exit /b 1 )
if exist "%OUT%" (
  mkdir "%KEEP%"
  for %%k in (models tierlm-usage chats logs) do if exist "%OUT%\%%k" move "%OUT%\%%k" "%KEEP%\%%k" >nul
  for %%k in (tierlm-settings.json) do if exist "%OUT%\%%k" move "%OUT%\%%k" "%KEEP%\%%k" >nul
  rem One that could not be moved, a file in it open in another program, must not be deleted with the old build below.
  for %%k in (models tierlm-usage chats logs tierlm-settings.json) do if exist "%OUT%\%%k" ( echo Stopped: %OUT%\%%k could not be moved aside, a program has it open. Nothing was deleted. Close that program, move what is in %KEEP% back into %OUT%, delete %KEEP% and build again. & exit /b 1 )
)
if exist "%OUT%" rmdir /s /q "%OUT%"
mkdir "%OUT%\web" "%OUT%\web\vendor" "%OUT%\web\fonts" "%OUT%\models" "%OUT%\licenses" || exit /b 1
for %%t in (server run bench devices inspect plan kv embed) do copy /y "%BDIR%\tierlm-%%t.exe" "%OUT%\" >nul || exit /b 1
rem ggml's engines: one CPU engine per x86 generation (tierlm loads the best one this PC supports), plus CUDA
copy /y "%BDIR%\ggml*.dll" "%OUT%\" >nul || ( echo The ggml engine files ^(ggml*.dll^) are missing from %BDIR%. & exit /b 1 )
rem our processor engine, one file for every x86-64 CPU; ggml's, if an older build left any, stay out
del /q "%OUT%\ggml-cpu*.dll" 2>nul
copy /y "%BDIR%\tierlm-cpu.dll" "%OUT%\" >nul || ( echo The CPU engine ^(tierlm-cpu.dll^) is missing. & exit /b 1 )
copy /y web\index.html "%OUT%\web\" >nul
copy /y web\bench.html "%OUT%\web\" >nul || exit /b 1
copy /y web\bench-data.js "%OUT%\web\" >nul || exit /b 1
copy /y web\vendor\katex.min.js "%OUT%\web\vendor\" >nul || exit /b 1
copy /y web\fonts\*.woff2 "%OUT%\web\fonts\" >nul || exit /b 1
copy /y web\fonts\OFL.txt "%OUT%\licenses\fonts-OFL.txt" >nul || exit /b 1
if /i "%FLAVOR%"=="full" (
  rem NVIDIA's redistributable runtime: cudart, cuBLAS, cuBLASLt (CUDA 12 keeps them in bin, CUDA 13 in bin\x64)
  for %%d in ("%CUDA_PATH%\bin" "%CUDA_PATH%\bin\x64") do (
    for %%f in ("%%~d\cudart64_*.dll" "%%~d\cublas64_*.dll" "%%~d\cublasLt64_*.dll") do copy /y "%%~f" "%OUT%\" >nul
  )
  if not exist "%OUT%\cublasLt64_*.dll" ( echo Could not find the CUDA runtime DLLs under "%CUDA_PATH%". & exit /b 1 )
  if exist "%CUDA_PATH%\EULA.txt" copy /y "%CUDA_PATH%\EULA.txt" "%OUT%\licenses\NVIDIA-CUDA-EULA.txt" >nul
)
copy /y scripts\start-tierlm.bat "%OUT%\" >nul
copy /y scripts\start-tierlm-console.bat "%OUT%\" >nul
copy /y scripts\start-tierlm-with-log.bat "%OUT%\" >nul
rem (ROCm: AMD's engine and runtime; the start files then put the rocm folder on PATH, see :collect_hip)
if /i "%FLAVOR%"=="rocm" call :collect_hip || exit /b 1
mkdir "%OUT%\docs" && copy /y docs\*.md "%OUT%\docs\" >nul
(echo tierlm %VER%& echo.& echo Start here: docs\GETTING_STARTED.md& echo Problems: docs\FAQ.md& echo Project page: https://github.com/EHTi-Chad/tierlm& echo.& echo 1. Put a supported .gguf model in the models folder.& echo 2. Double-click start-tierlm.bat.& echo.& echo No browser: edit start-tierlm-console.bat, then double-click it. See docs\CONSOLE.md.) > "%OUT%\README-FIRST.txt"
copy /y LICENSE "%OUT%\licenses\tierlm-LICENSE.txt" >nul
copy /y THIRD_PARTY_NOTICES.md "%OUT%\licenses\" >nul
copy /y third_party\ggml\LICENSE "%OUT%\licenses\ggml-LICENSE.txt" >nul
copy /y third_party\httplib\LICENSE "%OUT%\licenses\cpp-httplib-LICENSE.txt" >nul
copy /y third_party\json\LICENSE.MIT "%OUT%\licenses\nlohmann-json-LICENSE.txt" >nul
copy /y web\vendor\katex-LICENSE.txt "%OUT%\licenses\katex-LICENSE.txt" >nul
copy /y third_party\stb\LICENSE "%OUT%\licenses\stb_image-LICENSE.txt" >nul
echo Put your .gguf model file in this folder.> "%OUT%\models\PUT-MODEL-HERE.txt"

echo == Zipping ==
if exist "dist\%NAME%.zip" del "dist\%NAME%.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\%NAME%\*' -DestinationPath 'dist\%NAME%.zip'" || exit /b 1
powershell -NoProfile -Command "(Get-FileHash 'dist\%NAME%.zip' -Algorithm SHA256).Hash.ToLower() + '  %NAME%.zip' | Out-File -Encoding ascii 'dist\%NAME%.zip.sha256'"
echo.
if exist "%KEEP%" (
  if exist "%KEEP%\models" robocopy "%KEEP%\models" "%OUT%\models" /e /move /njh /njs /nfl /ndl >nul
  for %%k in (tierlm-usage chats logs tierlm-settings.json) do if exist "%KEEP%\%%k" move "%KEEP%\%%k" "%OUT%\%%k" >nul
  rmdir /s /q "%KEEP%" 2>nul
)
echo Done: dist\%NAME%.zip
type "dist\%NAME%.zip.sha256"
exit /b 0

rem ---- ROCm ----------------------------------------------------------------------------------------------------------
rem ggml's AMD engine, built on its own with ROCm's clang from ggml's sources (it loads next to the ggml-base.dll built
rem above, from the same sources). TIERLM_ROCM: the Python environment ROCm 10 is installed in (e.g. C:\rocm-sdk).
:build_hip
if not defined TIERLM_ROCM ( echo The ROCm build needs TIERLM_ROCM: the folder ROCm 10 is installed in ^(scripts\install-rocm.bat^). & exit /b 1 )
if not exist "%TIERLM_ROCM%\Scripts\activate.bat" ( echo No ROCm Python environment in "%TIERLM_ROCM%". & exit /b 1 )
call "%TIERLM_ROCM%\Scripts\activate.bat"
for /f "usebackq delims=" %%i in (`rocm-sdk path --root`) do set "HIP_PATH=%%i"
for /f "usebackq delims=" %%i in (`rocm-sdk path --bin`) do set "ROCM_BIN=%%i"
if not defined HIP_PATH ( echo rocm-sdk did not say where ROCm is. & exit /b 1 )
set "HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode"
set "HIP_PLATFORM=amd"
set "LLVM_PATH=%HIP_PATH%\lib\llvm"
echo == Building AMD's ROCm engine for %TIERLM_ROCM_TARGETS% ==
cmake -S third_party\ggml -B build-release-hip -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=%HIP_PATH%" -DGGML_BACKEND_DL=ON -DGGML_NATIVE=OFF -DGGML_CPU=OFF -DGGML_HIP=ON -DGGML_CUDA_GRAPHS=ON "-DGGML_CUDA_FA_QUANTS=q4_0-q4_0;q5_0-q5_0;q8_0-q8_0;f16-f16;bf16-bf16" -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF "-DCMAKE_C_COMPILER=%HIP_PATH%\lib\llvm\bin\clang.exe" "-DCMAKE_CXX_COMPILER=%HIP_PATH%\lib\llvm\bin\clang++.exe" -DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types "-DCMAKE_HIP_COMPILER=%HIP_PATH%\lib\llvm\bin\clang.exe" "-DHIP_PATH=%HIP_PATH%" "-DAMDGPU_TARGETS=%TIERLM_ROCM_TARGETS%" || exit /b 1
cmake --build build-release-hip --target ggml-hip || exit /b 1
exit /b 0

rem AMD's runtime: amdhip64_7, rocm_kpack and amd_comgr next to tierlm-server (ahead of the older copies AMD's driver
rem puts in System32); the maths libraries in rocm\bin with their kernel folders, and the GPU kernel packs in
rem rocm\.kpack, where rocBLAS looks for them (..\.kpack from its own folder). Every card family installed is taken.
:collect_hip
copy /y build-release-hip\bin\ggml-hip.dll "%OUT%\" >nul || ( echo ggml-hip.dll is missing from build-release-hip\bin. & exit /b 1 )
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\collect-rocm.ps1 -Rocm "%TIERLM_ROCM%" -Out "%OUT%" || exit /b 1
exit /b 0
