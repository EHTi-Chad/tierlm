@echo off
rem builds make_deepseek4.cpp into the folder given: make_deepseek4.bat OUTDIR
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /fp:fast /arch:AVX2 /EHsc /std:c++17 /DNOMINMAX /Fo"%~1\\" /Fe"%~1\make_deepseek4.exe" "%~dp0make_deepseek4.cpp"
