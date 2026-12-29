@echo off
rem where.bat OUTDIR : builds where.cpp (processor only, no card)
set "NoDefaultCurrentDirectoryInExePath="
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cd /d "%~1" || exit /b 1
cl /nologo /O2 /openmp /EHsc /std:c++17 "%~dp0where.cpp" /Fe:where.exe || exit /b 1
