@echo off
rem Builds a PREVIEW of tierlm with the new ggml-free Qwen4 engine for an AMD tester's Windows PC, and zips it into dist\.
rem     scripts\package-preview-amd.bat 0.9.13-preview1
rem The AMD half of scripts\package-preview.bat: run both from the same commit, with the same version. For the Radeon
rem RX 9070 XT, 9070 and 9070 GRE (gfx1201) and any x86 processor. One double-click file (START-AMD-TEST.bat) and
rem README-FIRST.txt with the test and what to send back. No settings, chats or models go in.
rem Needs Visual Studio 2022 (its headers and cmake/ninja) and ROCm 10 from AMD's Python packages (scripts\install-rocm.bat)
rem in C:\rocm-sdk, or the folder TIERLM_ROCM names. Other cards: TIERLM_ROCM_TARGETS, e.g. "gfx1200;gfx1201"; each needs
rem its kernel package in that folder (install-rocm.bat gets them), and TIERLM_AMD_NAME for the zip's name.
setlocal EnableDelayedExpansion
if "%~1"=="" ( echo usage: scripts\package-preview-amd.bat VERSION   e.g. 0.9.13-preview1 & exit /b 1 )
set "VER=%~1"
cd /d "%~dp0.."
if not defined TIERLM_ROCM set "TIERLM_ROCM=C:\rocm-sdk"
if not defined TIERLM_ROCM_TARGETS set "TIERLM_ROCM_TARGETS=gfx1201"
if not defined TIERLM_AMD_NAME set "TIERLM_AMD_NAME=rx9070"
set "NAME=tierlm-%VER%-windows-%TIERLM_AMD_NAME%"
set "OUT=dist\%NAME%"
if exist "%OUT%" ( echo %OUT% is already there: move or delete it first ^(it may hold settings, chats or models^). & exit /b 1 )

rem ---- Visual Studio 2022, then ROCm's clang for everything (the programs hold HIP code, so one compiler links them) ----
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\preview-vs.txt" 2>nul
set /p VSDIR=<"%TEMP%\preview-vs.txt"
if not defined VSDIR ( echo Visual Studio 2022 not found. & exit /b 1 )
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if not exist "%TIERLM_ROCM%\Scripts\activate.bat" ( echo No ROCm in "%TIERLM_ROCM%" ^(scripts\install-rocm.bat^). & exit /b 1 )
call "%TIERLM_ROCM%\Scripts\activate.bat"
set "HIP_PATH="
for /f "usebackq delims=" %%i in (`rocm-sdk path --root`) do set "HIP_PATH=%%i"
if not defined HIP_PATH ( echo rocm-sdk did not say where ROCm is. & exit /b 1 )
set "LB=%HIP_PATH%\lib\llvm\bin"
if not exist "%LB%\clang++.exe" ( echo ROCm's clang++.exe is not in "%LB%". & exit /b 1 )
set "HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode"
set "HIP_PLATFORM=amd"
set "PATH=%LB%;%HIP_PATH%\bin;%PATH%"
set "HP=%HIP_PATH:\=/%"
set "LB=%LB:\=/%"
set "BDIR=build-preview-amd"
cmake -S . -B %BDIR% -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_PORTABLE=ON -DTIERLM_CUDA=OFF -DTIERLM_VULKAN=OFF -DGGML_HIP=ON -DTIERLM_Q4X_ENGINE=ON ^
  -DTIERLM_OPENMP=OFF -DTIERLM_VERSION=%VER% "-DTIERLM_Q4X_HIP_ARCHS=%TIERLM_ROCM_TARGETS%" "-DAMDGPU_TARGETS=%TIERLM_ROCM_TARGETS%" ^
  "-DGPU_TARGETS=%TIERLM_ROCM_TARGETS%" "-DCMAKE_HIP_ARCHITECTURES=%TIERLM_ROCM_TARGETS%" "-DCMAKE_PREFIX_PATH=%HP%" "-DHIP_PATH=%HP%" ^
  "-DCMAKE_C_COMPILER=%LB%/clang.exe" "-DCMAKE_CXX_COMPILER=%LB%/clang++.exe" "-DCMAKE_HIP_COMPILER=%LB%/clang++.exe" ^
  -DCMAKE_C_FLAGS=-Wno-error=incompatible-pointer-types -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF || exit /b 1
cmake --build %BDIR% --target tierlm-server tierlm-run tierlm-devices || exit /b 1

rem ---- the package ----
mkdir "%OUT%\web\vendor" "%OUT%\web\fonts" "%OUT%\models" "%OUT%\licenses" || exit /b 1
for %%t in (server run devices) do copy /y "%BDIR%\tierlm-%%t.exe" "%OUT%\" >nul || exit /b 1
copy /y "%BDIR%\ggml*.dll" "%OUT%\" >nul || exit /b 1
rem our processor engine, one file for every x86-64 CPU; ggml's, if an older build left any, stay out
del /q "%OUT%\ggml-cpu*.dll" 2>nul
copy /y "%BDIR%\tierlm-cpu.dll" "%OUT%\" >nul || ( echo The CPU engine ^(tierlm-cpu.dll^) is missing. & exit /b 1 )
if not exist "%OUT%\ggml-hip.dll" ( echo ggml's AMD engine is missing. & exit /b 1 )
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\collect-rocm.ps1 -Rocm "%TIERLM_ROCM%" -Out "%OUT%" || exit /b 1
rem (its note is about the release's zip, with Vulkan)
del "%OUT%\README-ROCM.txt"
rem AMD's runtime files need Microsoft's C++ runtime, which a PC may not have: Visual Studio's redistributable copies
set "CRT="
for /d %%d in ("%VSDIR%\VC\Redist\MSVC\14*") do if exist "%%~d\x64\Microsoft.VC143.CRT\msvcp140.dll" set "CRT=%%~d\x64\Microsoft.VC143.CRT"
if not defined CRT ( echo Visual Studio's C++ redistributable files were not found. & exit /b 1 )
for %%f in (msvcp140 vcruntime140 vcruntime140_1) do copy /y "%CRT%\%%f.dll" "%OUT%\" >nul || exit /b 1
for %%f in (index.html bench.html bench-data.js) do copy /y "web\%%f" "%OUT%\web\" >nul || exit /b 1
copy /y web\vendor\katex.min.js "%OUT%\web\vendor\" >nul || exit /b 1
copy /y web\fonts\*.woff2 "%OUT%\web\fonts\" >nul || exit /b 1
copy /y web\fonts\OFL.txt "%OUT%\licenses\fonts-OFL.txt" >nul
copy /y LICENSE "%OUT%\licenses\tierlm-LICENSE.txt" >nul
copy /y THIRD_PARTY_NOTICES.md "%OUT%\licenses\" >nul
copy /y third_party\ggml\LICENSE "%OUT%\licenses\ggml-LICENSE.txt" >nul
copy /y third_party\httplib\LICENSE "%OUT%\licenses\cpp-httplib-LICENSE.txt" >nul
copy /y third_party\json\LICENSE.MIT "%OUT%\licenses\nlohmann-json-LICENSE.txt" >nul
copy /y web\vendor\katex-LICENSE.txt "%OUT%\licenses\katex-LICENSE.txt" >nul
copy /y third_party\stb\LICENSE "%OUT%\licenses\stb_image-LICENSE.txt" >nul
for %%d in (amd_comgr hipcc) do if exist "%TIERLM_ROCM%\Lib\site-packages\_rocm_sdk_core\share\doc\%%d\LICENSE.txt" copy /y "%TIERLM_ROCM%\Lib\site-packages\_rocm_sdk_core\share\doc\%%d\LICENSE.txt" "%OUT%\licenses\AMD-%%d-LICENSE.txt" >nul
copy /y scripts\start-amd-test.bat "%OUT%\START-AMD-TEST.bat" >nul || exit /b 1
powershell -NoProfile -Command "(Get-Content scripts\amd-test-readme.txt) -replace '@VER@','%VER%' | Set-Content -Encoding ascii '%OUT%\README-FIRST.txt'" || exit /b 1
echo Put your .gguf model file in this folder, or choose your own models folder on the page.> "%OUT%\models\PUT-MODEL-HERE.txt"
rem (the last commit that changed the program's code: later ones that only touch notes or scripts build the same)
for /f "delims=" %%c in ('git log -1 --format^=%%h -- engine src tools web third_party CMakeLists.txt') do set "COMMIT=%%c"
set "DIRTY="
for /f "delims=" %%c in ('git status --porcelain -- engine src tools web third_party CMakeLists.txt') do set "DIRTY= with uncommitted changes"
echo tierlm %VER%, AMD preview, built from commit %COMMIT%%DIRTY% for %TIERLM_ROCM_TARGETS%> "%OUT%\BUILD.txt"
echo == Zipping ==
if exist "dist\%NAME%.zip" del "dist\%NAME%.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\%NAME%\*' -DestinationPath 'dist\%NAME%.zip'" || exit /b 1
powershell -NoProfile -Command "(Get-FileHash 'dist\%NAME%.zip' -Algorithm SHA256).Hash.ToLower() + '  %NAME%.zip' | Out-File -Encoding ascii 'dist\%NAME%.zip.sha256'"
type "%OUT%\BUILD.txt"
echo Done: dist\%NAME%.zip
type "dist\%NAME%.zip.sha256"
exit /b 0
