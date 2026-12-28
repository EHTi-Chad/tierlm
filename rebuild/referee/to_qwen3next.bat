@echo off
rem builds to_qwen3next.cpp into the folder given: to_qwen3next.bat OUTDIR
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /fp:fast /arch:AVX2 /EHsc /std:c++17 /DNOMINMAX /Fo"%~1\\" /Fe"%~1\to_qwen3next.exe" "%~dp0to_qwen3next.cpp"
