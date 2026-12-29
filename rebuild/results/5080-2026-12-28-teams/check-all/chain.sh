# chain.sh PREV NAME JOB...: q.sh NAME JOB... once queue PREV has finished (one queue at a time)
H=$(cd "$(dirname "$0")" && pwd); p=$1; shift
until grep -q "^queue $p done" /c/dev/referee/check2/q-$p.log 2>/dev/null; do sleep 5; done
bash $H/q.sh "$@"
