# queue.sh JOB...: each job of jobs.sh under the card's lock, one after another; a line a job in C:/dev/referee/ramx/queue.log
R=$(dirname "$0"); cd /c/dev/referee/ramx
for j in "$@"; do
  echo "== $j $(date +%H:%M:%S)"
  bash $R/lock.sh bash -c "source $R/jobs.sh; echo \"   got the card \$(date +%H:%M:%S)\"; $j"
done
echo "queue done $(date +%H:%M:%S)"
