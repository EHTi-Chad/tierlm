@echo off
rem Builds a portable Windows release of tierlm and zips it into dist\.
rem Run from a Visual Studio Developer Command Prompt, in the project folder, with the CUDA toolkit (12.8 or 12.9:
rem RTX 50-series needs 12.8+):
rem     scripts\package-windows.bat 0.9.13
rem For NVIDIA GeForce RTX 20, 30, 40 and 50 cards. Older, AMD and Intel cards stay on 0.9.12 (an AMD test zip:
rem scripts\package-preview-amd.bat). NVIDIA's CUDA runtime is built in: users install nothing but their graphics driver.
setlocal
if "%~1"=="" ( echo usage: scripts\package-windows.bat VERSION   e.g. 0.9.13 & exit /b 1 )
set "VER=%~1"
cd /d "%~dp0.."
rem CUDA architectures for the build: the cards in scope. Releases are built and tested with CUDA 12.8 or 12.9 and stop
rem here with another; a developer build (version "dev") may use CUDA 13.
rem (Worked out here, outside the bracketed block below: batch reads a whole block before running any of it.)
set "ARCHS=75;86;89;120"
rem A test build may name fewer (TIERLM_CUDA_ARCHS, e.g. "86;89;120"): quicker to build, for the cards it's tried on
if defined TIERLM_CUDA_ARCHS if /i "%VER:~-3%"=="dev" set "ARCHS=%TIERLM_CUDA_ARCHS%"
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

set "NAME=tierlm-%VER%-windows"
set "BDIR=build-release"
echo == Building ^(portable: any x86 processor, static runtime, RTX 20/30/40/50^) ==
rem CUDA architectures: 75 = RTX 20, 86 = RTX 30, 89 = RTX 40, 120 = RTX 50
cmake -S . -B build-release -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON -DTIERLM_Q4X_DEV_TYPES=OFF -DTIERLM_PORTABLE=ON "-DCMAKE_CUDA_ARCHITECTURES=%ARCHS%" -DTIERLM_VERSION=%VER% || exit /b 1
cmake --build %BDIR% || exit /b 1
rem nothing newer than plain x86-64 may run while the program loads (preview 8 stopped at once on PCs without AVX-512)
python rebuild\referee\cpu_start_check.py "%BDIR%\tierlm-cpu.dll" "%BDIR%\tierlm-server.exe" || ( echo The start-up check failed, or Python is missing: no zip. & exit /b 1 )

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
rem the processor's part, one file for every x86-64 CPU
copy /y "%BDIR%\tierlm-cpu.dll" "%OUT%\" >nul || ( echo The CPU engine ^(tierlm-cpu.dll^) is missing. & exit /b 1 )
copy /y web\index.html "%OUT%\web\" >nul
copy /y web\bench.html "%OUT%\web\" >nul || exit /b 1
copy /y web\bench-data.js "%OUT%\web\" >nul || exit /b 1
copy /y web\vendor\katex.min.js "%OUT%\web\vendor\" >nul || exit /b 1
copy /y web\fonts\*.woff2 "%OUT%\web\fonts\" >nul || exit /b 1
copy /y web\fonts\OFL.txt "%OUT%\licenses\fonts-OFL.txt" >nul || exit /b 1
if exist "%CUDA_PATH%\EULA.txt" copy /y "%CUDA_PATH%\EULA.txt" "%OUT%\licenses\NVIDIA-CUDA-EULA.txt" >nul
copy /y scripts\start-tierlm.bat "%OUT%\" >nul
copy /y scripts\start-tierlm-console.bat "%OUT%\" >nul
copy /y scripts\start-tierlm-with-log.bat "%OUT%\" >nul
mkdir "%OUT%\docs" && copy /y docs\*.md "%OUT%\docs\" >nul
(echo tierlm %VER%& echo.& echo Start here: docs\GETTING_STARTED.md& echo Problems: docs\FAQ.md& echo Project page: https://github.com/EHTi-Chad/tierlm& echo.& echo 1. Put a supported .gguf model in the models folder.& echo 2. Double-click start-tierlm.bat.& echo.& echo No browser: edit start-tierlm-console.bat, then double-click it. See docs\CONSOLE.md.) > "%OUT%\README-FIRST.txt"
copy /y LICENSE "%OUT%\licenses\tierlm-LICENSE.txt" >nul
copy /y THIRD_PARTY_NOTICES.md "%OUT%\licenses\" >nul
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
