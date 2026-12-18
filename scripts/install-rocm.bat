@echo off
rem Installs AMD ROCm 10 (from AMD's Python packages) for building tierlm's ROCm engine, into C:\rocm-sdk or the folder
rem given, with the GPU kernel package of each card family the ROCm build covers. About 6-10 GB. Then:
rem     set TIERLM_ROCM=C:\rocm-sdk
rem     scripts\package-windows.bat VERSION rocm
setlocal
set "DEST=%~1"
if "%DEST%"=="" set "DEST=C:\rocm-sdk"
set "IDX=https://stable.repo.amd.com/rocm/whl-next/"
set "VER=10.0.0"
set "FAMS=gfx1030 gfx1031 gfx1032 gfx1100 gfx1101 gfx1102 gfx1151 gfx1200 gfx1201"
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
if not exist "%DEST%\Scripts\python.exe" %PY% -m venv "%DEST%" || ( echo Could not make a Python environment in %DEST%. & exit /b 1 )
call "%DEST%\Scripts\activate.bat"
python -m pip install --upgrade pip >nul
python -m pip install --index-url %IDX% "rocm[libraries,devel]==%VER%" || exit /b 1
for %%f in (%FAMS%) do python -m pip install --index-url %IDX% "rocm-sdk-device-%%f==%VER%" || exit /b 1
rocm-sdk init
echo Done: ROCm %VER% in %DEST%, with kernels for %FAMS%
