# full.sh TAG EXE: tune; two complete replies; a long prompt; three more complete replies; all checked by MSVC
T=$1; X=$2; cd /c/dev/referee/qsa; B=C:/dev/tierlm-rebuild; rm -f srv/server.log
python srv.py start $X $B/dist/tierlm-0.9.13-windows/web TIERLM_TEST_PC_RAM_MB=31700,10000 TIERLM_RAM_POOL_MB=17600; python srv.py tune
for k in 1 2; do python srv.py chat human.txt 9000 1 $T-c$k; done
python srv.py chat longq.txt 200 0 $T-long
for k in 3 4 5; do python srv.py chat human.txt 9000 1 $T-c$k; done
python srv.py stop; python cc.py txt-$T-c?.txt 2>/dev/null | grep -v vswhere; echo "$T: lost: $(grep -c 'has no place' srv/server.log), errors in log: $(grep -ci 'error' srv/server.log)"; tail -c 300 txt-$T-long.txt; cp srv/server.log log-$T.txt
