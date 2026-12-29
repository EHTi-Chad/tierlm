# q.sh NAME JOB...: jobs one after another, each under the card lock (taken once a job, given back after it; lock.sh leaves 20 seconds before
# asking again). A job is one or more runs joined by " + " (a few short runs share a turn on the card, as the other agent's jobs do); a run is
# "SCRIPT TAG [ENV=V ...]": SCRIPT.sh of this folder, its output in C:/dev/referee/integ2/TAG.out. Settings for the script itself (LENS, REPS,
# IDS, N, PARTS ...) go before it: "LENS=4096 base TAG ...". One queue at a time.
H=$(cd "$(dirname "$0")" && pwd); cd /c/dev/referee/integ2; n=$1; shift
for j in "$@"; do
  bash $H/lock.sh "gdn2-i8o $(echo $j | cut -c1-40)" bash $H/runs.sh "$j" >> q-$n.log 2>&1
done; echo "$(date +%H:%M:%S) done" >> q-$n.log
