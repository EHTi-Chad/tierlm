# eb.sh TAG: the quick engine build (RTX 50 only), the new programs copied to C:/dev/referee/integ2/bin when both linked. Run it under lock.sh.
T=$1; cd /c/dev/referee/integ2; before=$(stat -c %Y /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe)
cmd //c "C:\dev\referee\dev.bat tierlm-logits tierlm-server" > build-$T.txt 2>&1
after=$(stat -c %Y /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe)
if grep -q " error\|FAILED\|cannot open" build-$T.txt || [ "$before" = "$after" ]; then grep -n " error\|FAILED\|cannot open" build-$T.txt | head -30 | cut -c1-400; echo "$T rc 1 BUILD FAILED or nothing built"; exit 1; fi
cp /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe /c/dev/tierlm-rebuild/build-dev/tierlm-server.exe /c/dev/tierlm-rebuild/build-dev/*.dll bin/ && echo "$T rc 0 built and copied"
