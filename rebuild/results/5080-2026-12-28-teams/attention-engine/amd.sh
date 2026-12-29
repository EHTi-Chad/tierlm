# amd.sh TAG: check-cards amd. No model is loaded. Run it under lock.sh.
T=$1; cd /c/dev/referee/attention
cmd //c "C:\dev\tierlm-rebuild\scripts\check-cards.bat amd" > check-amd.txt 2>&1; r=$?; tail -2 check-amd.txt; echo "$T rc $r"
