# after.sh JOB NAME JOB...: q.sh NAME JOB... once the job JOB (left running on its own) has given the card back
H=$(cd "$(dirname "$0")" && pwd); j=$1; shift
until grep -q "gave the card back" /c/dev/referee/check2/j-$j.out 2>/dev/null; do sleep 5; done
bash $H/q.sh "$@"
