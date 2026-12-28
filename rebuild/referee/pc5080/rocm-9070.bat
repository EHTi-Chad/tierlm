@echo off
rem ROCm 10 for the RX 9070 family only (scripts\install-rocm.bat gets every family)
setlocal
set "IDX=https://stable.repo.amd.com/rocm/whl-next/"
if not exist C:\rocm-sdk\Scripts\python.exe py -3 -m venv C:\rocm-sdk || python -m venv C:\rocm-sdk || exit /b 1
call C:\rocm-sdk\Scripts\activate.bat
python -m pip install --no-cache-dir --index-url %IDX% "rocm[libraries,devel]==10.0.0" || exit /b 1
python -m pip install --no-cache-dir --index-url %IDX% "rocm-sdk-device-gfx1201==10.0.0" || exit /b 1
rocm-sdk init || exit /b 1
rocm-sdk path --root
