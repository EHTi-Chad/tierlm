# lock.sh NAME CMD...: one job on the card: waits for C:/dev/referee/card.lock, runs CMD, frees it.
# (It asks every few milliseconds: another agent's jobs followed each other with no gap, and a slower wait never got a turn. After its own job it
# leaves 20 seconds before asking again, so it doesn't do the same to others.)
who=$1; shift
[ -f /c/dev/referee/mixers/last-release ] && { d=$(( $(date +%s) - $(cat /c/dev/referee/mixers/last-release) )); [ $d -lt 20 ] && sleep $((20 - d)); }
python - "$who" <<'PY' || { echo "lock not free after 4 hours"; exit 9; }
import os,sys,time
t=time.time()
while True:
    try: os.mkdir('C:/dev/referee/card.lock'); break
    except OSError: pass
    if time.time()-t>4*3600: sys.exit(9)
    time.sleep(0.003)
open('C:/dev/referee/card.lock/owner.txt','w').write(sys.argv[1]+' '+time.strftime('%H:%M:%S')+'\n')
PY
trap 'rm -rf /c/dev/referee/card.lock; date +%s > /c/dev/referee/mixers/last-release' EXIT
if nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -i tierlm; then echo "a tierlm program is on the card: not mine, not started"; exit 8; fi
"$@"
