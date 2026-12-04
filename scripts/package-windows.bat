@echo off
rem Builds a portable Windows release of tierlm and zips it into dist\.
rem Run from a Visual Studio Developer Command Prompt, in the project folder, with the CUDA toolkit (12.8 or 12.9:
rem RTX 50-series needs 12.8+, the Tesla V100 needs 12.x) and the Vulkan SDK installed:
rem     scripts\package-windows.bat 0.4.0
rem One download for every PC: it contains both GPU engines and picks one at start-up. NVIDIA GeForce RTX cards
rem use CUDA (fastest on NVIDIA); Intel Arc, AMD Radeon and older NVIDIA cards use Vulkan; with no GPU, the CPU.
rem NVIDIA's CUDA runtime DLLs are bundled, so users install nothing but their normal graphics driver.
rem     scripts\package-windows.bat 0.4.0 lite      tierlm-0.4.0-windows-lite.zip: Vulkan only, about 20 MB. Runs on
rem                                                Intel, AMD and NVIDIA GPUs (slower than CUDA on NVIDIA). Needs no CUDA toolkit to build.
rem     scripts\package-windows.bat 0.4.0 both      both of the above
setlocal
if "%~1"=="" ( echo usage: scripts\package-windows.bat VERSION [lite^|both]   e.g. 0.4.0 both & exit /b 1 )
set "VER=%~1"
set "FLAVOR=%~2"
if "%FLAVOR%"=="" set "FLAVOR=full"
if /i "%FLAVOR%"=="vulkan" set "FLAVOR=lite"
cd /d "%~dp0.."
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
rem CUDA architectures for the full build. Volta (the V100) needs CUDA 12.8 or 12.9: CUDA 13 can't build for it, so a
rem release stops here rather than ship without it. A developer build (version "dev") on CUDA 13 leaves the V100 out.
rem (Worked out here, outside the bracketed block below: batch reads a whole block before running any of it.)
set "ARCHS=70;75;86;89;120"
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
echo NOTE: CUDA 13 found: this developer build leaves out the Tesla V100 ^(releases need CUDA 12.8 or 12.9^).
set "ARCHS=75;86;89;120"
goto archs_done
:archs_wrong
echo The release build needs CUDA 12.8 or 12.9 ^(CUDA 13 dropped the Tesla V100^). Found:
nvcc --version | findstr /c:"release"
echo Point CUDA_PATH and PATH at CUDA 12.9, or install it next to the current one.
exit /b 1
:archs_done

if /i "%FLAVOR%"=="full" (
  set "NAME=tierlm-%VER%-windows"
  set "BDIR=build-release"
  echo == Building ^(portable: a CPU engine for every x86 generation, static runtime, CUDA for Tesla V100 and RTX 20/30/40/50 + Vulkan^) ==
  rem CUDA architectures: 70 = Tesla V100 / Titan V (Volta), 75 = RTX 20, 86 = RTX 30, 89 = RTX 40, 120 = RTX 50
  cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON -DTIERLM_VULKAN=ON -DTIERLM_PORTABLE=ON "-DCMAKE_CUDA_ARCHITECTURES=%ARCHS%" -DTIERLM_OPENMP=%OMP% -DTIERLM_VERSION=%VER% || exit /b 1
) else if /i "%FLAVOR%"=="lite" (
  set "NAME=tierlm-%VER%-windows-lite"
  set "BDIR=build-release-vulkan"
  echo == Building ^(portable: a CPU engine for every x86 generation, static runtime, Vulkan only^) ==
  cmake -S . -B build-release-vulkan -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_VULKAN=ON -DTIERLM_PORTABLE=ON -DTIERLM_OPENMP=%OMP% -DTIERLM_VERSION=%VER% || exit /b 1
) else ( echo unknown option "%FLAVOR%": leave it out, or use lite or both & exit /b 1 )
cmake --build %BDIR% || exit /b 1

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
rem ggml's engines: one CPU engine per x86 generation (tierlm loads the best one this PC supports), plus CUDA and Vulkan
copy /y "%BDIR%\ggml*.dll" "%OUT%\" >nul || ( echo The ggml engine files ^(ggml*.dll^) are missing from %BDIR%. & exit /b 1 )
if not exist "%OUT%\ggml-cpu-x64.dll" ( echo The CPU engines are missing: is TIERLM_PORTABLE on? & exit /b 1 )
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
