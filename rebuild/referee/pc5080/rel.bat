@echo off
set "NoDefaultCurrentDirectoryInExePath="
set "VSCMD_SKIP_SENDTELEMETRY=1"
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin;%PATH%"
cmake --build C:\dev\tierlm-rebuild\build-release --target tierlm-server tierlm-logits
