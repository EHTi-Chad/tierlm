@echo off
rem compute-sanitizer memcheck on the crashing DFlash guessing run (short). Writes results\san-<time>.
setlocal
set "REF=C:\dev\referee"
set "SRC=C:\dev\tierlm-rebuild"
set "MODEL=G:\Models\nvidia\Qwen4-35B-A3B-NVFP4\nvidia-Qwen4-35B.NVFP4.gguf"
set "BDIR="
for %%v in (12.8 12.9) do if exist "%SRC%\build-gate-cu%%v\build.ninja" set "BDIR=%SRC%\build-gate-cu%%v" & set "CUDA_VER=%%v"
set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v%CUDA_VER%"
set "PATH=%CUDA_ROOT%\bin;%BDIR%;%BDIR%\bin;%PATH%"
set "SAN=%CUDA_ROOT%\compute-sanitizer\compute-sanitizer.exe"
for /f %%t in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HHmmss"') do set "STAMP=%%t"
set "RES=%REF%\results\san-%STAMP%"
mkdir "%RES%" 2>nul
if not exist "%SAN%" ( echo no compute-sanitizer at %SAN% > "%RES%\error.txt" & exit /b 1 )
set "TIERLM_ENGINE=2"
set "TIERLM_Q4X_ACCEPT=1"
set "TIERLM_Q4X_DRAFT_VOCAB=32768"
set "TIERLM_ENGINE_GRAPH=0"
echo memcheck, graphs off...
"%SAN%" --tool memcheck --show-backtrace device --print-limit 20 --log-file "%RES%\memcheck-nograph.txt" "%BDIR%\tierlm-logits.exe" "%MODEL%" --gen-spec 48 1 2 3 4 5 6 7 8 9 10 > "%RES%\out1.txt" 2> "%RES%\err1.txt"
echo exit %ERRORLEVEL% >> "%RES%\err1.txt"
set "TIERLM_ENGINE_GRAPH="
echo memcheck, graphs on...
"%SAN%" --tool memcheck --show-backtrace device --print-limit 20 --log-file "%RES%\memcheck-graph.txt" "%BDIR%\tierlm-logits.exe" "%MODEL%" --gen-spec 48 1 2 3 4 5 6 7 8 9 10 > "%RES%\out2.txt" 2> "%RES%\err2.txt"
echo exit %ERRORLEVEL% >> "%RES%\err2.txt"
echo done > "%RES%\done.txt"
exit /b 0
