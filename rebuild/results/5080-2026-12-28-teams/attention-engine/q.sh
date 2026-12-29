# q.sh NAME JOB...: jobs one after another, each under the card lock. A job is "base TAG [ENV=V ...]" or "acc TAG [ENV=V ...]" (quoted)
cd /c/dev/referee/attention; n=$1; shift
for j in "$@"; do set -- $j; k=$1; t=$2; shift 2
  bash lock.sh "attention-engine $t" env "$@" bash $k.sh $t > $t.out 2>&1; echo "$(date +%H:%M:%S) $t: $(grep -c . $t.out) lines, $(grep 'rc ' $t.out)" >> q-$n.log
done; echo done >> q-$n.log
