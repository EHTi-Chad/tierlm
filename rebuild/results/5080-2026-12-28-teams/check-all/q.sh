# q.sh NAME JOB...: the jobs (functions of jobs.sh) one after another, each under the card's lock; a line a job in C:/dev/referee/check2/q-NAME.log,
# each job's output in C:/dev/referee/check2/j-JOB.out. One queue at a time.
H=$(cd "$(dirname "$0")" && pwd); n=$1; shift; W=/c/dev/referee/check2
for j in "$@"; do
  echo "== $j asked $(date +%H:%M:%S)" >> $W/q-$n.log
  bash $H/lock.sh "$j" bash -c "source $H/jobs.sh; $j" > $W/j-$j.out 2>&1
  echo "   $j done $(date +%H:%M:%S) ($(grep -c 'rc ' $W/j-$j.out) runs)" >> $W/q-$n.log
done; echo "queue $n done $(date +%H:%M:%S)" >> $W/q-$n.log
