# q2.sh JOB...: the jobs one after another, each its own turn on the card. Output: C:/dev/referee/check-ahead/j-JOB.out; q.log says when each ran
H=$(cd "$(dirname "$0")" && pwd); W=/c/dev/referee/check-ahead
for j in "$@"; do bash $H/lock.sh "ahead-check $j" bash -c "echo \"$j start \$(date +%H:%M:%S)\" >> $W/q.log; bash $H/jobs2.sh $j" > $W/j-$j.out 2>&1; echo "$j end $(date +%H:%M:%S) rc $?" >> $W/q.log; done
