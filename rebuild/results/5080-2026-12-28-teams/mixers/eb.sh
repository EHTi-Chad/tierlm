# eb.sh TAG: the quick engine build under the lock; the new programs copied to bin when both linked
cd /c/dev/referee; before=$(stat -c %Y /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe)
bash mixers/lock.sh "mixers build" cmd //c "C:\dev\referee\dev.bat tierlm-logits tierlm-server" > mixers/build-$1.txt 2>&1
after=$(stat -c %Y /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe)
if grep -q " error\|FAILED\|cannot open" mixers/build-$1.txt || [ "$before" = "$after" ]; then grep -n " error\|FAILED\|cannot open" mixers/build-$1.txt | head -20 | cut -c1-300; echo "BUILD FAILED or nothing built"; exit 1; fi
cp /c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe /c/dev/tierlm-rebuild/build-dev/tierlm-server.exe /c/dev/tierlm-rebuild/build-dev/*.dll mixers/bin/ && echo "built and copied"
