@echo off
rem ==================================================================================================================
rem  tierlm referee: builds the "rebuild" branch with CUDA and measures the yardsticks this PC runs (Y1-Y4), with
rem  nobody present. Accuracy is checked first; a candidate that changes the output gets no speed figures.
rem    Double-click it, or run "gate.bat nopause" (Task Scheduler: no window waiting at the end).
rem  Results: C:\dev\referee\results\latest\gate-results.md (and .json). Every command: the newest results folder.
rem  Needs: Visual Studio 2022 (C++), the CUDA toolkit below, Git, Python 3.10+. See README.md beside this file.
rem ==================================================================================================================
setlocal EnableExtensions DisableDelayedExpansion

rem ---------------------------------------------- SETTINGS ----------------------------------------------------------
rem  REFEREE_HOME  the referee's own folder: this file, the bundle, candidates.txt, the saved reference, the results
rem  BUNDLE        the rebuild branch as one file (made by make-bundle.sh); without it, SRC is used as it is
rem  SRC           where the rebuild branch is checked out and built (its own folder: never C:\tierlm)
rem  MAIN_CLONE    your usual clone: its copy of ggml is borrowed for the submodule (no download if it has the commit)
rem  CUDA_VER      the CUDA toolkit to build with: 12.8 (PLAN, Chad's decision). 12.9 works too (the releases until now)
rem  CUDA_ARCHS    GPU generations to build for: 120 = RTX 50 (this PC). 75;86;89;120 = every target card, slower build
rem  PY            Python (the tests' environment has numpy and gguf, needed for the kernel parity fixtures)
set "REFEREE_HOME=C:\dev\referee"
set "BUNDLE=C:\dev\referee\tierlm-rebuild.bundle"
set "SRC=C:\dev\tierlm-rebuild"
set "MAIN_CLONE=C:\dev\tierlm"
set "CUDA_VER=12.8"
rem  ON: build the new ggml-free Qwen4 step (TIERLM_ENGINE=2 candidates). If it fails to build, the run goes on without it.
set "Q4X=ON"
set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%CUDA_VER%"
rem  If the chosen toolkit is missing but 12.9 is installed, build with 12.9 and say so in the log.
if not exist "%CUDA_ROOT%\bin\nvcc.exe" if exist "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe" (
  echo CUDA %CUDA_VER% not installed: building with CUDA 12.9 instead.
  set "CUDA_VER=12.9"
  set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
)
set "CUDA_ARCHS=120"
set "PY=C:\dev\tierlm-oracle\Scripts\python.exe"

rem  The models. Put the exact files here; a setting still holding FILL_IN is looked for under MODELS_ROOT (used
rem  only when exactly one file matches: *Qwen4*35B*A3B*NVFP4*.gguf, *Qwen4*35B*A3B*UD-Q4_K_XL*.gguf).
rem    MODEL_NVFP4  Qwen4-35B-A3B NVFP4 from NVIDIA            (Y1, Y2)
rem    MODEL_Q4KXL  Qwen4-35B-A3B UD-Q4_K_XL from Unsloth      (Y3, Y4); a split model: its -00001-of- file
rem  A draft (mtp) or DFlash file is found beside the model the way tierlm-server finds it.
set "MODELS_ROOT=G:\Models"
set "MODEL_NVFP4=G:\Models\nvidia\Qwen4-35B-A3B-NVFP4\nvidia-Qwen4-35B.NVFP4.gguf"
set "MODEL_Q4KXL=G:\Models\unsloth\Qwen4-35B-A3B\UD-Q4_K_XL\Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"

rem  What to run
rem    YARDSTICKS    any of Y1 Y2 Y3 Y4
rem    CANDIDATES_FILE  one candidate a line: name ^| VAR=value VAR2=value ^| note   (the baseline is always added)
rem    QUICK         1: one rep, short replies, no 256K run: about a quarter of the time, for checking the setup
rem    REPS          reps per figure (the median is reported)
rem    REPLY_TOKENS  reply length timed (greedy, fixed length)
rem    N_ACC         reply tokens in the accuracy check
rem    RUN_256K      1: also tierlm-run at 256K context (plain replies, its own timer)
rem    Y4_VRAM_MB    the VRAM limit of Y4
rem    FAMILIES      1: also run the tiny-model tests (every model family) on this build's GPU
rem    PARITY        1: also build and run the kernel parity tests (rebuild\referee\parity and engine\kernels' kernels_gpu)
rem    RECAPTURE     1: capture the accuracy reference again (it is kept between runs; do this only on purpose)
set "YARDSTICKS=Y1 Y2 Y3 Y4"
set "CANDIDATES_FILE=C:\dev\referee\candidates.txt"
set "QUICK=0"
set "REPS=3"
set "REPLY_TOKENS=1024"
set "N_ACC=256"
set "RUN_256K=1"
set "Y4_VRAM_MB=16384"
set "FAMILIES=1"
set "PARITY=1"
set "RECAPTURE=0"
rem  Basalt's figures (PLAN.md) and the accuracy tolerances: README.md, "Settings you may change".
set "BASALT_Y1_PROMPT=12000"
set "BASALT_Y1_REPLY=580"
set "BASALT_Y2_REPLY=313"
rem ------------------------------------------------------------------------------------------------------------------

set "PAUSE_AT_END=yes"
if /i "%~1"=="nopause" set "PAUSE_AT_END=no"
if /i "%~1"=="quick" set "QUICK=1"
if /i "%~2"=="quick" set "QUICK=1"
rem  short: about 30-40 minutes. Y1 and Y2 on NVFP4 only, one rep, the new-step candidates in candidates-short.txt,
rem  no family or parity tests. For a quick yes/no on a change, not for publishing.
if /i "%~1"=="short" set "SHORT=1"
if /i "%~2"=="short" set "SHORT=1"
if "%SHORT%"=="1" set "QUICK=1"
if "%SHORT%"=="1" set "YARDSTICKS=Y1 Y2"
if "%SHORT%"=="1" set "FAMILIES=0"
if "%SHORT%"=="1" set "PARITY=0"
if "%SHORT%"=="1" set "CANDIDATES_FILE=%~dp0candidates-short.txt"
rem  QUICK: the settings above would otherwise win over gate.py's short-run defaults (1 rep, 256-token replies, 64
rem  checked tokens) and keep the 256K run on: cleared here so QUICK really is short.
if "%QUICK%"=="1" (
  set "REPS="
  set "REPLY_TOKENS="
  set "N_ACC="
  set "RUN_256K=0"
)
rem  The folders are made absolute and tidied first (/ to \, .. resolved, trailing \ dropped), then none of the folders
rem  this script writes to may be C:\tierlm or inside it, however it was typed.
call :norm SRC "%SRC%"
call :norm REFEREE_HOME "%REFEREE_HOME%"
call :norm CANDIDATES_FILE "%CANDIDATES_FILE%"
call :running_copy "%SRC%" || goto bad_src
call :running_copy "%REFEREE_HOME%" || goto bad_src
call :running_copy "%CANDIDATES_FILE%" || goto bad_src
if not exist "%REFEREE_HOME%\results" mkdir "%REFEREE_HOME%\results"
for /f "usebackq delims=" %%t in (`powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HHmmss"`) do set "STAMP=%%t"
if not defined STAMP set "STAMP=run"
set "LOG=%REFEREE_HOME%\results\gate-bat-%STAMP%.log"
set "PARITY_OUT=%REFEREE_HOME%\results\parity-%STAMP%"
call :say tierlm referee %STAMP%: log in %LOG%

rem ---- Python ----
if exist "%PY%" goto py_ok
set "PY="
for /f "usebackq delims=" %%p in (`py -3 -c "import sys;print(sys.executable)" 2^>nul`) do set "PY=%%p"
if not defined PY for /f "usebackq delims=" %%p in (`python -c "import sys;print(sys.executable)" 2^>nul`) do set "PY=%%p"
if not defined PY goto no_python
:py_ok
call :say Python: %PY%
rem  The family tests and the kernel parity fixtures need numpy, gguf, torch and transformers. They go in a
rem  Python environment of the referee's own (made once, about 2-3 GB, 5-15 minutes), never in your system Python.
set "PYENV=%REFEREE_HOME%\pyenv"
if exist "%PYENV%\Scripts\python.exe" goto pyenv_ok
if not "%FAMILIES%%PARITY%"=="00" (
  call :say Setting up the referee's test Python in %PYENV%: once, 5-15 minutes
  "%PY%" -m venv "%PYENV%" >>"%LOG%" 2>&1
  "%PYENV%\Scripts\python.exe" -m pip install --upgrade pip >>"%LOG%" 2>&1
  "%PYENV%\Scripts\python.exe" -m pip install numpy gguf safetensors transformers tokenizers pillow >>"%LOG%" 2>&1
  "%PYENV%\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu >>"%LOG%" 2>&1
)
:pyenv_ok
if exist "%PYENV%\Scripts\python.exe" set "PY=%PYENV%\Scripts\python.exe"
if exist "%PYENV%\Scripts\python.exe" call :say Test Python: %PY%

rem ---- the source: the rebuild branch from the bundle into SRC ----
git --version >nul 2>&1 || goto no_git
if not exist "%BUNDLE%" goto src_nobundle
if exist "%SRC%\.git" goto src_fetch
call :say Cloning the rebuild branch from the bundle into %SRC%
git clone --branch rebuild "%BUNDLE%" "%SRC%" >>"%LOG%" 2>&1 || goto src_fail
goto src_sub
:src_fetch
set "DIRTY="
for /f "delims=" %%s in ('git -C "%SRC%" status --porcelain --untracked-files^=no') do set "DIRTY=1"
if defined DIRTY goto src_dirty
call :say Updating %SRC% from the bundle
git -C "%SRC%" fetch "%BUNDLE%" "+refs/heads/rebuild:refs/remotes/bundle/rebuild" >>"%LOG%" 2>&1 || goto src_fail
git -C "%SRC%" checkout --detach refs/remotes/bundle/rebuild >>"%LOG%" 2>&1 || goto src_fail
goto src_sub
:src_nobundle
if not exist "%SRC%\.git" goto no_src
call :say No bundle at %BUNDLE%: building %SRC% as it is
:src_sub
git -C "%SRC%" submodule init >>"%LOG%" 2>&1
if exist "%MAIN_CLONE%\.git\modules\third_party\ggml" git -C "%SRC%" config submodule.third_party/ggml.url "%MAIN_CLONE%/.git/modules/third_party/ggml"
git -C "%SRC%" -c protocol.file.allow=always submodule update >>"%LOG%" 2>&1 && goto src_done
call :say The ggml commit is not in %MAIN_CLONE%: fetching it from GitHub
git -C "%SRC%" config submodule.third_party/ggml.url https://github.com/EHTi-Chad/ggml.git
if exist "%SRC%\.git\modules\third_party\ggml" git --git-dir="%SRC%\.git\modules\third_party\ggml" remote set-url origin https://github.com/EHTi-Chad/ggml.git >>"%LOG%" 2>&1
git -C "%SRC%" submodule update >>"%LOG%" 2>&1 || goto sub_fail
:src_done
git -C "%SRC%" log -1 --oneline
git -C "%SRC%" log -1 --oneline >>"%LOG%" 2>&1

rem ---- Visual Studio 2022 and the CUDA toolkit ----
if defined VCINSTALLDIR goto vs_ok
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto no_vs
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%TEMP%\referee-vs.txt" 2>nul
set "VSDIR="
set /p VSDIR=<"%TEMP%\referee-vs.txt"
if not defined VSDIR goto no_vs
rem  vcvars starts a telemetry helper (vctip.exe) that inherits and keeps open whatever file its output goes to,
rem  which locked the log for the rest of the run. Telemetry off, and its output to nul.
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if not defined VCINSTALLDIR goto no_vs
:vs_ok
call :say Visual Studio: %VCINSTALLDIR%
if not exist "%CUDA_ROOT%\bin\nvcc.exe" goto no_cuda
set "CUDA_PATH=%CUDA_ROOT%"
set "PATH=%CUDA_ROOT%\bin;%PATH%"
"%CUDA_ROOT%\bin\nvcc.exe" --version | findstr /c:"release %CUDA_VER%" >nul || goto no_cuda
call :say CUDA toolkit %CUDA_VER%: %CUDA_ROOT%
set "CUDA_FWD=%CUDA_ROOT:\=/%"

rem ---- build ----
set "BUILD_DIR=%SRC%\build-gate-cu%CUDA_VER%"
call :say Building tierlm in %BUILD_DIR% (the first build takes 10-30 minutes)
:configure
cmake -S "%SRC%" -B "%BUILD_DIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DTIERLM_CUDA=ON "-DTIERLM_Q4X_ENGINE=%Q4X%" "-DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCHS%" "-DCMAKE_CUDA_COMPILER=%CUDA_FWD%/bin/nvcc.exe" "-DCUDAToolkit_ROOT=%CUDA_FWD%" >>"%LOG%" 2>&1 || goto build_fail
cmake --build "%BUILD_DIR%" --target tierlm-logits tierlm-run tierlm-chat-check tierlm-tok-test tierlm-devices >>"%LOG%" 2>&1 && goto build_ok
if /i not "%Q4X%"=="ON" goto build_fail
call :say The build with the new Qwen4 step failed: building again without it ^(the q4x candidates will run the old engine^). See the log.
set "Q4X=OFF"
goto configure
:build_ok
rem  The tiny-model tests (FAMILIES=1) also run tierlm-embed, tierlm-vision and tierlm-dflash-check. Built apart: if
rem  one of them fails to build, only its tests fail (families.py says "not built"), not the gate.
if "%FAMILIES%"=="1" cmake --build "%BUILD_DIR%" --target tierlm-embed tierlm-vision tierlm-dflash-check >>"%LOG%" 2>&1
"%BUILD_DIR%\tierlm-devices.exe" >>"%LOG%" 2>&1
call :say Build done

rem ---- kernel parity (optional; failures are reported, they don't stop the gate) ----
rem  Fixtures from engine\kernels\tests\gen_fixtures.py (the one generator: every reference finite). Three tests on
rem  them: the referee's parity_cpu and parity_gpu, and line c's kernels_gpu (window product, activation quantizer,
rem  tile MMA on the card; engine\kernels, built for sm_75/86/89/120 by its own CMake file).
if not "%PARITY%"=="1" goto parity_done
mkdir "%PARITY_OUT%" 2>nul
call :say Kernel parity: building and running
"%PY%" -I "%SRC%\engine\kernels\tests\gen_fixtures.py" "%PARITY_OUT%\fixtures" >"%PARITY_OUT%\fixtures.txt" 2>&1
set "PDIR=%SRC%\build-parity-cu%CUDA_VER%"
cmake -S "%SRC%\rebuild\referee\parity" -B "%PDIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DTLM_PARITY_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCHS%" "-DCMAKE_CUDA_COMPILER=%CUDA_FWD%/bin/nvcc.exe" "-DPython3_EXECUTABLE=%PY%" >"%PARITY_OUT%\build.txt" 2>&1
cmake --build "%PDIR%" --target parity_cpu parity_gpu >>"%PARITY_OUT%\build.txt" 2>&1
if exist "%PDIR%\parity_cpu.exe" ( "%PDIR%\parity_cpu.exe" "%PARITY_OUT%\fixtures" >"%PARITY_OUT%\parity-cpu.txt" 2>&1 ) else ( echo parity_cpu did not build: see build.txt>"%PARITY_OUT%\parity-cpu.txt" )
if exist "%PDIR%\parity_gpu.exe" ( "%PDIR%\parity_gpu.exe" "%PARITY_OUT%\fixtures" >"%PARITY_OUT%\parity-gpu.txt" 2>&1 ) else ( echo parity_gpu did not build: see build.txt>"%PARITY_OUT%\parity-gpu.txt" )
set "KDIR=%SRC%\build-kernels-cu%CUDA_VER%"
cmake -S "%SRC%\engine\kernels" -B "%KDIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DTLM_KERNELS_CUDA=ON "-DCMAKE_CUDA_COMPILER=%CUDA_FWD%/bin/nvcc.exe" "-DPython3_EXECUTABLE=%PY%" >"%PARITY_OUT%\kernels-build.txt" 2>&1
cmake --build "%KDIR%" --target kernels_gpu >>"%PARITY_OUT%\kernels-build.txt" 2>&1
if exist "%KDIR%\kernels_gpu.exe" ( "%KDIR%\kernels_gpu.exe" "%PARITY_OUT%\fixtures" >"%PARITY_OUT%\kernels-gpu.txt" 2>&1 ) else ( echo kernels_gpu did not build: see kernels-build.txt>"%PARITY_OUT%\kernels-gpu.txt" )
:parity_done

rem ---- the gate itself ----
if not exist "%CANDIDATES_FILE%" copy /y "%SRC%\rebuild\referee\candidates.txt" "%CANDIDATES_FILE%" >nul
set "GATE_BIN=%BUILD_DIR%"
set "GATE_SRC=%SRC%"
set "RESULTS_DIR=%REFEREE_HOME%\results"
set "REF_DIR=%REFEREE_HOME%\reference"
call :say Measuring now. Y1-Y4 with two candidates take an hour or more. A short check: set QUICK to 1
"%PY%" -I "%SRC%\rebuild\referee\gate\gate.py" --bin "%BUILD_DIR%" --src "%SRC%" --home "%REFEREE_HOME%"
set "RC=%ERRORLEVEL%"
call :say gate.py finished with code %RC%. Results: %REFEREE_HOME%\results\latest\gate-results.md
goto end

:bad_src
echo SRC, REFEREE_HOME and CANDIDATES_FILE must not be C:\tierlm or inside it (the copy you run). Change them at the top of this file.
echo   SRC=%SRC%
echo   REFEREE_HOME=%REFEREE_HOME%
echo   CANDIDATES_FILE=%CANDIDATES_FILE%
set "RC=1" & goto end
:no_python
call :say STOP: no Python found. Set PY at the top of this file.
set "RC=1" & goto end
:no_git
call :say STOP: Git is not on PATH.
set "RC=1" & goto end
:no_src
call :say STOP: no bundle at %BUNDLE% and no checkout in %SRC%. See README.md, "Getting the code onto this PC".
set "RC=1" & goto end
:src_dirty
call :say STOP: %SRC% has uncommitted changes and the referee will not overwrite them. Commit or remove them, or delete the folder.
set "RC=1" & goto end
:src_fail
call :say STOP: could not get the rebuild branch from %BUNDLE%. See %LOG%.
set "RC=1" & goto end
:sub_fail
call :say STOP: could not check out third_party\ggml. See %LOG%.
set "RC=1" & goto end
:no_vs
call :say STOP: Visual Studio 2022 with C++ was not found (CUDA 12 needs 2022, not 2026).
set "RC=1" & goto end
:no_cuda
call :say STOP: CUDA %CUDA_VER% was not found at %CUDA_ROOT%. Install it or change CUDA_VER.
set "RC=1" & goto end
:build_fail
call :say STOP: the build failed. The end of %LOG% says why.
set "RC=1" & goto end

:say
echo %*
>>"%LOG%" echo %*
exit /b 0

:norm
rem  %1: a variable to set; %2: a path. Sets it to the full path: / turned to \, a \\?\ prefix dropped, .. and repeated \
rem  resolved by Windows, no trailing \ (except after a drive letter).
set "N_P=%~2"
if not defined N_P exit /b 0
set "N_P=%N_P:/=\%"
if "%N_P:~0,4%"=="\\?\" set "N_P=%N_P:~4%"
for %%I in ("%N_P%") do set "N_P=%%~fI"
:norm_strip
if "%N_P:~-1%"=="\" (
    if not "%N_P:~-2%"==":\" (
        set "N_P=%N_P:~0,-1%"
        goto norm_strip
    )
)
set "%~1=%N_P%"
exit /b 0

:running_copy
rem  Exit code 1 when %1 (already tidied by :norm) is C:\tierlm or a folder or file inside it.
set "G_P=%~1"
if /i "%G_P%"=="C:\tierlm" exit /b 1
if /i "%G_P:~0,10%"=="C:\tierlm\" exit /b 1
exit /b 0

:end
if /i "%PAUSE_AT_END%"=="yes" pause
exit /b %RC%
