#!/bin/bash
# card.sh LOG CMD...: one job on the card. Takes C:/dev/referee/card.lock (waits up to 25 min), runs CMD, frees the lock, also on failure.
L=/c/dev/referee/card.lock; LOG=$1; shift
for i in $(seq 1 50); do mkdir $L 2>/dev/null && break; [ $i = 50 ] && { echo "card busy: $(cat $L/owner.txt 2>/dev/null)"; exit 9; }; sleep 30; done
echo "deltanet builder (part 2), $(date +%H:%M:%S)" > $L/owner.txt
trap 'rm -rf $L' EXIT
if nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -qi tierlm; then echo "a tierlm program is on the card: not run"; exit 8; fi
"$@" > "$LOG" 2>&1; echo "rc $?" >> "$LOG"
