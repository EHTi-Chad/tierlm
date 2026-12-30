# watch.sh FILE WORD [SECONDS]: waits until WORD is in FILE (or the time is up), then shows the end of it
for i in $(seq 1 $(( ${3:-110} / 5 ))); do grep -q -- "$2" "$1" 2>/dev/null && break; sleep 5; done
tail -n ${LINES_:-14} "$1" | cut -c1-210; cat /c/dev/referee/card.lock/owner.txt 2>/dev/null; date +%H:%M:%S
