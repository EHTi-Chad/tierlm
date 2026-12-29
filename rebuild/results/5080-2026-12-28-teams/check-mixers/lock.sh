# lock.sh CMD...: one job on the card. Waits for C:/dev/referee/card.lock (asks about once a second), runs CMD, frees the lock.
# Leaves 20 seconds after its own last job before asking again.
W=/c/dev/referee/checker
[ -f $W/last-release ] && { d=$(( $(date +%s) - $(cat $W/last-release) )); [ $d -lt 20 ] && sleep $((20 - d)); }
python - <<'PY' || { echo "lock not free after 3 hours"; exit 9; }
import os,sys,time
t=time.time()
while True:
    try: os.mkdir('C:/dev/referee/card.lock'); break
    except OSError: pass
    if time.time()-t>3*3600: sys.exit(9)
    time.sleep(1.0)
open('C:/dev/referee/card.lock/owner.txt','w').write('checker '+time.strftime('%H:%M:%S')+'\n')
PY
trap 'rm -rf /c/dev/referee/card.lock; date +%s > /c/dev/referee/checker/last-release' EXIT
if nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -i tierlm; then echo "a tierlm program is on the card: not mine, not started"; exit 8; fi
"$@"
