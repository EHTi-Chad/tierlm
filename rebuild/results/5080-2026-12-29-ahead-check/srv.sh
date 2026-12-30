# srv.sh TAG [ENV=V ...]: one server start with ahead.py; output also in s-TAG.txt
H=$(cd "$(dirname "$0")" && pwd); T=$1; cd /c/dev/referee/check-ahead; bash $H/busy.sh | tee s-$T.txt; python -X utf8 $H/ahead.py "$@" 2>&1 | tee -a s-$T.txt; bash $H/busy.sh | tee -a s-$T.txt
