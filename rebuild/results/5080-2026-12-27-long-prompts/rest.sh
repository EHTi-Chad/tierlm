# rest.sh: stalled drive; drafter hand-over old/new (same text?); then the page, old and new, small and 4K
cd /c/dev/referee/qsa; X=C:/dev/tierlm-rebuild/build-dev/ts-7.exe; NEW=C:/dev/tierlm-rebuild/web; OLD=C:/dev/referee/qsa/web-old; N=/c/Users/BBO/.lmstudio/.internal/utils/node.exe
L="draft_max=3 speculative=true lookup=-1 live_experts=false"
echo "== stall 3 s every 100th check"; python srv.py start $X $NEW TIERLM_TEST_ROWS_STALL_MS=3000; python srv.py load $L | cut -c1-60; python srv.py chat human.txt 900 0 stall; python srv.py stop; sleep 2
for a in 0 1 0 1; do echo "== drafter new=$a"; python srv.py start $X $NEW TIERLM_Q4X_DFL_PROMPT=$a TIERLM_Q4X_PREFILL_EMBED1=$a >/dev/null; python srv.py load $L | cut -c1-60; for k in 1 2 3; do python srv.py chat longq.txt 60 0 dfl$a-$k; python srv.py chat human.txt 40 0 x >/dev/null; done; [ $a = 0 ] && python srv.py chat human.txt 900 0 dfl0-h || python srv.py chat human.txt 900 0 dfl1-h; python srv.py stop >/dev/null; sleep 2; done
cmp txt-dfl0-1.txt txt-dfl1-1.txt && echo same long; cmp txt-dfl0-h.txt txt-dfl1-h.txt && echo same code; cmp txt-stall.txt txt-dfl1-h.txt && echo same after a stall
