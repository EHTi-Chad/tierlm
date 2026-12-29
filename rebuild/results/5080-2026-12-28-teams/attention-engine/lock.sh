# lock.sh NAME CMD...: one job on the card: waits for C:/dev/referee/card.lock, runs CMD, frees it.
# (It asks once a second; after its own job it leaves 20 seconds before asking again, so others get turns. From 4:17 to 4:42 AM it asked ten times
# a second: see "Slips" in the README.)
who=$1; shift
[ -f /c/dev/referee/attention/last-release ] && { d=$(( $(date +%s) - $(cat /c/dev/referee/attention/last-release) )); [ $d -lt 20 ] && sleep $((20 - d)); }
python - "$who" <<'PY' || { echo "lock not free after 4 hours"; exit 9; }
import os,sys,time
t=time.time()
while True:
    try: os.mkdir('C:/dev/referee/card.lock'); break
    except OSError: pass
    if time.time()-t>4*3600: sys.exit(9)
    time.sleep(1.0)
open('C:/dev/referee/card.lock/owner.txt','w').write(sys.argv[1]+' '+time.strftime('%H:%M:%S')+'\n')
PY
trap 'rm -rf /c/dev/referee/card.lock; date +%s > /c/dev/referee/attention/last-release' EXIT
if nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -i tierlm; then echo "a tierlm program is on the card: not mine, not started"; exit 8; fi
"$@"
