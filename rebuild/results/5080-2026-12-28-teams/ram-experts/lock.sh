# lock.sh NAME CMD...: one job on the card: waits for C:/dev/referee/card.lock, runs CMD, frees it.
# (It asks every 5 ms: asking every 30, 10, 2 or 0.1 s never got a turn between two other agents' queues, 01:00 to 01:35. After its own job it leaves
# 20 seconds before asking again, so it doesn't do the same to others.)
who=$1; shift
[ -f /c/dev/referee/ram-experts/last-release ] && { d=$(( $(date +%s) - $(cat /c/dev/referee/ram-experts/last-release) )); [ $d -lt 20 ] && sleep $((20 - d)); }
python - <<'PY' || { echo "lock not free after 4 hours: $(cat /c/dev/referee/card.lock/owner.txt 2>/dev/null)"; exit 9; }
import os,sys,time
t=time.time()
while time.time()-t < 4*3600:
    try: os.mkdir('C:/dev/referee/card.lock'); sys.exit(0)
    except OSError: time.sleep(0.005)
sys.exit(1)
PY
echo "$who $(date +%H:%M:%S)" > /c/dev/referee/card.lock/owner.txt
trap 'date +%s > /c/dev/referee/ram-experts/last-release; rm -rf /c/dev/referee/card.lock' EXIT
for i in 1 2 3 4 5 6; do nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -qi tierlm || break; sleep 5; done   # (the job before may still be leaving the card)
if nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -i tierlm; then echo "a tierlm program is on the card: not mine, not started"; exit 8; fi
"$@"
