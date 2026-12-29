# runs.sh "RUN + RUN ...": a job's runs, one after another (called by q.sh under the lock)
H=$(cd "$(dirname "$0")" && pwd); cd /c/dev/referee/integ2
echo "$1" | sed 's/ + /\n/g' | while read -r r; do set -- $r; pre=""; while [[ $1 == *=* ]]; do pre="$pre $1"; shift; done; k=$1; t=$2; shift 2
  env $pre bash $H/$k.sh $t "$@" > $t.out 2>&1 < /dev/null; echo "$(date +%H:%M:%S) $t: $(grep -c . $t.out) lines, $(grep 'rc ' $t.out | tr '\n' ' ')"
done
