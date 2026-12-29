# devnv.sh TAG: the quick engine build, copied to bin when both programs linked, then check-cards nvidia. No model is loaded. Run it under lock.sh.
T=$1; cd /c/dev/referee/attention; before=$(stat -c %Y /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe)
cmd //c "C:\dev\referee\dev.bat tierlm-logits tierlm-server" > build-$T.txt 2>&1
after=$(stat -c %Y /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe)
if grep -q " error\|FAILED\|cannot open" build-$T.txt || [ "$before" = "$after" ]; then grep -n " error\|FAILED\|cannot open" build-$T.txt | head -20 | cut -c1-300; echo "$T rc 1 BUILD FAILED or nothing built"; exit 1; fi
cp /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe /c/dev/tierlm-rebuild/build-dev/tierlm-server.exe /c/dev/tierlm-rebuild/build-dev/*.dll bin/ && echo "built and copied"
cmd //c "C:\dev\tierlm-rebuild\scripts\check-cards.bat nvidia" > check-nvidia.txt 2>&1; r=$?; tail -2 check-nvidia.txt; echo "$T rc $r"
