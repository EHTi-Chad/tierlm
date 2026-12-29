# t.sh TAG [ARGS;ARGS...]: build the standalone mixer test, then run it under the card lock (once for each ARGS); output in TAG.txt
cd /c/dev/referee/mixers; rm -f hc16_gpu.exe
cmd //c "C:\dev\tierlm-rebuild\engine\kernels\tests\hc16_gpu.bat C:\dev\referee\mixers build" > build-$1.txt 2>&1
[ -f hc16_gpu.exe ] || { grep -B1 -A3 "error" build-$1.txt | head -40; echo BUILD FAILED; exit 1; }
IFS=';' read -ra runs <<< "${2:- }"
: > $1.txt
for a in "${runs[@]}"; do bash lock.sh mixers /c/dev/referee/mixers/hc16_gpu.exe $a 2>&1 | tee -a $1.txt; done
