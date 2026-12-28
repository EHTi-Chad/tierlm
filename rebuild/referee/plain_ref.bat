@echo off
rem builds plain_ref.cpp into the folder given: plain_ref.bat OUTDIR
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /fp:fast /arch:AVX2 /EHsc /std:c++17 /DNOMINMAX /Fo"%~1\\" /Fe"%~1\plain_ref.exe" "%~dp0plain_ref.cpp"
