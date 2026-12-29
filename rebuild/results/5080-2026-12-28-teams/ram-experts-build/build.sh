# build.sh N: the quick build of this worktree (C:/dev/referee/dev-ramx.bat), holding the card's lock; the programs go to C:/dev/referee/ramx/bin. Log: buildN.txt
R=$(dirname "$0"); W=/c/dev/referee/ramx; cd $W
bash $R/lock.sh cmd //c "C:\\dev\\referee\\dev-ramx.bat tierlm-logits tierlm-server" > build$1.txt 2>&1; rc=$?
grep -nE "error|FAILED" build$1.txt | head -20; tail -1 build$1.txt
[ $rc = 0 ] && cp /c/dev/tierlm-ramx/build-dev/tierlm-logits.exe /c/dev/tierlm-ramx/build-dev/tierlm-server.exe /c/dev/tierlm-ramx/build-dev/*.dll $W/bin/ && echo "build $1 copied"
