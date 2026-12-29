# card.sh LOG COMMAND... : one job on the card under the shared lock (C:\dev\referee\card.lock), output to LOG as well
L=/c/dev/referee/card.lock; log=$1; shift
until mkdir $L 2>/dev/null; do sleep 1; done
echo "i8-accuracy $(date +%H:%M:%S)" > $L/owner.txt
trap 'rm -rf $L' EXIT
"$@" 2>&1 | tee "$log"
rm -rf $L; trap - EXIT; sleep 20      # (the others get their turn before this asks again)
