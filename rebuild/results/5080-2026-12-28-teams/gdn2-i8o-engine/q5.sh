# q5.sh: after the timing queue: the AMD cards' code (scripts\check-cards.bat amd), under the lock
H=$(cd "$(dirname "$0")" && pwd); cd $H
while ps -ef | grep -v grep | grep -q "bash q4.sh"; do sleep 5; done   # (one queue at a time)
bash lock.sh "gdn2-i8o check-cards amd" bash cc.sh amd > /c/dev/referee/integ2/cc-amd.out 2>&1
