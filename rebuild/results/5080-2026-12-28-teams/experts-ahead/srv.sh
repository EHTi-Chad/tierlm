# srv.sh TAG SCRIPT [ENV=V ...]: a server test of the checker's (check-mixers/leak.py or chat.py; settings for it, N PARTS WARM ROUNDS, from the
# environment) with this folder's server, on a port of its own. Run it under lock.sh.
T=$1; S=$2; shift 2; cd /c/dev/referee/ahead
PORT=8058 python -X utf8 C:/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/check-mixers/$S.py C:/dev/referee/ahead/srv-$T C:/dev/referee/ahead/bin/tierlm-server.exe "$@"; echo "$T rc $?"
grep -E "ahead of|second version|own scales|BF16|not used|were read" srv-$T/log.txt | sort | uniq -c | cut -c1-260
