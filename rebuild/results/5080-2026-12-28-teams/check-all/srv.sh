# srv.sh TAG leak|chat [ENV=V ...]: a server test (this folder's leak.py or chat.py; their settings N PARTS WARM ROUNDS CONN VLIM MCHARS LONGCHARS from
# the environment) with C:/dev/referee/check2/bin/tierlm-server.exe on port 8061. Output C:/dev/referee/check2/srv-TAG.txt, the server's log srv-TAG/log.txt.
H=$(cd "$(dirname "$0")" && pwd); T=$1; S=$2; shift 2; W=/c/dev/referee/check2; cd $W
PORT=8061 python -X utf8 $H/$S.py C:/dev/referee/check2/srv-$T C:/dev/referee/check2/bin/tierlm-server.exe "$@" > srv-$T.txt 2>&1; echo "$T rc $?"
cut -c1-420 srv-$T.txt
