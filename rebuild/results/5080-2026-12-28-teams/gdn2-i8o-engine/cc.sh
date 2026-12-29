# cc.sh nvidia|amd: scripts\check-cards.bat for those cards (no model is loaded; it compiles for a long time, so it runs under lock.sh)
cd /c/dev/referee/integ2; cmd //c "C:\dev\tierlm-rebuild\scripts\check-cards.bat $1" > check-$1.txt 2>&1 < /dev/null; r=$?
grep -n " error\|FAILED" check-$1.txt | head -30 | cut -c1-400; grep "check-cards:" check-$1.txt; echo "check-$1 rc $r"
