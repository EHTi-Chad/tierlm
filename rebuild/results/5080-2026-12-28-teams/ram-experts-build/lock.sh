# lock.sh CMD...: one job on the card: waits for C:/dev/referee/card.lock (asks about once a second; three times a second from 04:25, and every 10 ms from 05:05 as the other queues by then did: asking less often, this one had no turn for 58 minutes), runs CMD, frees it.
# After its own job it leaves 20 seconds before asking again, so other queues get turns. LOCK_POLL=seconds between asks.
W=/c/dev/referee/ramx
[ -f $W/last-release ] && { d=$(( $(date +%s) - $(cat $W/last-release) )); [ $d -lt 20 ] && sleep $((20 - d)); }
LOCK_POLL=${LOCK_POLL:-0.01} python - <<'PY' || { echo "no lock (6 hours, or the wait was stopped by hand): $(cat /c/dev/referee/card.lock/owner.txt 2>/dev/null)"; exit 9; }
import os,sys,time
t=time.time(); p=float(os.environ.get('LOCK_POLL','1'))
while time.time()-t < 6*3600:
    try: os.mkdir('C:/dev/referee/card.lock'); sys.exit(0)
    except OSError: time.sleep(p)
sys.exit(1)
PY
echo "ramx $(date +%H:%M:%S)" > /c/dev/referee/card.lock/owner.txt
trap 'date +%s > $W/last-release; rm -rf /c/dev/referee/card.lock' EXIT
if [ -z "$NO_CARD_CHECK" ]; then
  for i in 1 2 3 4 5 6; do nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -qi tierlm || break; sleep 5; done   # (the job before may still be leaving the card)
  if nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -i tierlm; then echo "a tierlm program is on the card: not mine, not started"; exit 8; fi
fi
"$@"
