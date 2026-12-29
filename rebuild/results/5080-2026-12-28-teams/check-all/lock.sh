# lock.sh NAME CMD...: one job on the card: waits for C:/dev/referee/card.lock (asks once a second), runs CMD, frees it.
# Leaves 20 seconds after its own last job before asking again.
who=$1; shift; W=/c/dev/referee/check2
[ -f $W/last-release ] && { d=$(( $(date +%s) - $(cat $W/last-release) )); [ $d -lt 20 ] && sleep $((20 - d)); }
python - "$who" <<'PY' || { echo "lock not free after 5 hours"; exit 9; }
import os,sys,time
t=time.time()
while True:
    try: os.mkdir('C:/dev/referee/card.lock'); break
    except OSError: pass
    if time.time()-t>5*3600: sys.exit(9)
    time.sleep(1.0)
open('C:/dev/referee/card.lock/owner.txt','w').write('checker2 '+sys.argv[1]+' '+time.strftime('%H:%M:%S')+'\n')
PY
trap 'rm -rf /c/dev/referee/card.lock; date +%s > $W/last-release' EXIT
for i in 1 2 3 4 5 6; do nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -qi tierlm || break; sleep 5; done
if nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -i tierlm; then echo "a tierlm program is on the card: not mine, not started"; exit 8; fi
echo "   got the card $(date +%H:%M:%S)"
"$@"
echo "   gave the card back $(date +%H:%M:%S)"
