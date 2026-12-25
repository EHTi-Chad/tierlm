@echo off
rem Builds a PREVIEW of tierlm with the new ggml-free engine for another PC, and zips it into dist\.
rem     scripts\package-preview.bat 0.9.13-preview1
rem For GeForce RTX 50-series cards (sm_120) and any x86 processor: a CPU engine for every generation, the C runtime built
rem in, NVIDIA's CUDA runtime beside it. No settings, chats or models go in. Needs Visual Studio 2022 and CUDA 12.9.
rem     scripts\package-preview.bat 0.9.13-preview4 all     one zip for GeForce RTX 20, 30, 40 and 50 (sm_75, 86, 89, 120)
setlocal
if "%~1"=="" ( echo usage: scripts\package-preview.bat VERSION   e.g. 0.9.13-preview1 & exit /b 1 )
set "VER=%~1"
cd /d "%~dp0.."
set "TIERLM_CUDA_ARCHS=120"
set "CARDS=rtx50"
set "CARDTEXT=GeForce RTX 50-series cards"
set "BDIR=build-preview-portable"
if /i "%~2"=="all" (
  set "TIERLM_CUDA_ARCHS=75;86;89;120"
  set "CARDS=nvidia"
  set "CARDTEXT=GeForce RTX 20, 30, 40 and 50-series cards"
  set "BDIR=build-preview-nvidia"
)
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
set "VSDIR="
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\preview-vs.txt" 2>nul
set /p VSDIR=<"%TEMP%\preview-vs.txt"
if not defined VSDIR ( echo Visual Studio 2022 not found. & exit /b 1 )
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "CUDA_ROOT=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
if not exist "%CUDA_ROOT%\bin\nvcc.exe" ( echo CUDA 12.9 not found. & exit /b 1 )
set "PATH=%CUDA_ROOT%\bin;%PATH%"
cmake -S . -B %BDIR% -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON -DTIERLM_VULKAN=OFF -DTIERLM_PORTABLE=ON -DTIERLM_Q4X_ENGINE=ON "-DCMAKE_CUDA_ARCHITECTURES=%TIERLM_CUDA_ARCHS%" -DTIERLM_VERSION=%VER% || exit /b 1
cmake --build %BDIR% || exit /b 1
set "NAME=tierlm-%VER%-windows-%CARDS%"
set "OUT=dist\%NAME%"
if exist "%OUT%" ( echo %OUT% is already there: move or delete it first ^(it may hold settings, chats or models^). & exit /b 1 )
mkdir "%OUT%\web\vendor" "%OUT%\web\fonts" "%OUT%\models" "%OUT%\licenses" || exit /b 1
for %%t in (server run devices) do copy /y "%BDIR%\tierlm-%%t.exe" "%OUT%\" >nul || exit /b 1
copy /y "%BDIR%\ggml*.dll" "%OUT%\" >nul || exit /b 1
rem our processor engine, one file for every x86-64 CPU; ggml's, if an older build left any, stay out
del /q "%OUT%\ggml-cpu*.dll" 2>nul
copy /y "%BDIR%\tierlm-cpu.dll" "%OUT%\" >nul || ( echo The CPU engine ^(tierlm-cpu.dll^) is missing. & exit /b 1 )
for %%f in ("%CUDA_ROOT%\bin\cudart64_*.dll" "%CUDA_ROOT%\bin\cublas64_*.dll" "%CUDA_ROOT%\bin\cublasLt64_*.dll") do copy /y "%%~f" "%OUT%\" >nul || exit /b 1
for %%f in (index.html bench.html bench-data.js) do copy /y "web\%%f" "%OUT%\web\" >nul || exit /b 1
copy /y web\vendor\katex.min.js "%OUT%\web\vendor\" >nul || exit /b 1
copy /y web\fonts\*.woff2 "%OUT%\web\fonts\" >nul || exit /b 1
copy /y web\fonts\OFL.txt "%OUT%\licenses\fonts-OFL.txt" >nul
if exist "%CUDA_ROOT%\EULA.txt" copy /y "%CUDA_ROOT%\EULA.txt" "%OUT%\licenses\NVIDIA-CUDA-EULA.txt" >nul
copy /y LICENSE "%OUT%\licenses\tierlm-LICENSE.txt" >nul
copy /y THIRD_PARTY_NOTICES.md "%OUT%\licenses\" >nul
copy /y third_party\ggml\LICENSE "%OUT%\licenses\ggml-LICENSE.txt" >nul
copy /y third_party\httplib\LICENSE "%OUT%\licenses\cpp-httplib-LICENSE.txt" >nul
copy /y third_party\json\LICENSE.MIT "%OUT%\licenses\nlohmann-json-LICENSE.txt" >nul
copy /y web\vendor\katex-LICENSE.txt "%OUT%\licenses\katex-LICENSE.txt" >nul
copy /y third_party\stb\LICENSE "%OUT%\licenses\stb_image-LICENSE.txt" >nul
copy /y scripts\start-tierlm-preview.bat "%OUT%\" >nul || exit /b 1
echo Put your .gguf model file in this folder.> "%OUT%\models\PUT-MODEL-HERE.txt"
(
  echo tierlm %VER%: a PREVIEW of the new engine, for %CARDTEXT%.
  echo.
  echo 1. Unzip this into a folder of its own, not over your normal tierlm.
  echo 2. Double-click start-tierlm-preview.bat. Your browser opens http://127.0.0.1:8041.
  echo 3. Pick your models folder, then load a model the new engine runs:
  echo      Qwen4-35B-A3B: Unsloth's GGUF files. On an RTX 50 card also NVIDIA's NVFP4 file, with its DFlash2 folder beside it
  echo      ^(NVFP4 is for RTX 50 cards only^).
  echo      NemoChonk-Nano-95B-A7B: Unsloth's GGUF files. On a 16 GB card with 32 GB of RAM the 58 GB UD-Q8_K_XL runs from
  echo      VRAM, RAM and the SSD together.
  echo      Qwen3.5, 3.6 and 3.8, gpt-oss 20b and 120b, Gemma 4 ^(26B-A4B, E4B^), Qwen3.8 Flash-Next.
  echo    A model bigger than the card goes into VRAM first, then RAM, then the SSD.
  echo    Use 16-bit context memory, and tick "Keep the busiest experts in VRAM" and "Let the VRAM experts follow the conversation".
  echo.
  echo Tested on an RTX 5090, an RTX 5080 and an RTX 3070 laptop only so far. If a reply reads wrong or tierlm stops, please send back the file in the logs folder and
  echo each reply's tok/s. The log names your PC's parts, folders and the model, not what you write in chats.
  echo.
  echo When the new engine writes a reply, the window says "engine: replies run the ggml-free
  echo ... step" with the model's type. It reads those models' prompts too. Making a picture's words, and every other model, still use
  echo the engine of tierlm 0.9.12.
) > "%OUT%\README-FIRST.txt"
echo == Zipping ==
if exist "dist\%NAME%.zip" del "dist\%NAME%.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\%NAME%\*' -DestinationPath 'dist\%NAME%.zip'" || exit /b 1
powershell -NoProfile -Command "(Get-FileHash 'dist\%NAME%.zip' -Algorithm SHA256).Hash.ToLower() + '  %NAME%.zip' | Out-File -Encoding ascii 'dist\%NAME%.zip.sha256'"
echo Done: dist\%NAME%.zip
type "dist\%NAME%.zip.sha256"
exit /b 0
