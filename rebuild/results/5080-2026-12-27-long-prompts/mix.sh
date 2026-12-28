# mix.sh: chats with short and long prompts in turn; reply speed and answers by piece size, VRAM experts following
cd /c/dev/referee/qsa; X=C:/dev/tierlm-rebuild/build-dev/ts-8.exe
for p in 2048 8192 4096; do echo "== piece $p"; rm -f srv/server.log; python srv.py start $X C:/dev/tierlm-rebuild/web TIERLM_Q4X_PREFILL_PIECE=$p TIERLM_Q4X_PREFILL_SHARE=1 TIERLM_Q4X_HC_UPGATE=1 TIERLM_LEND_LOG=1 >/dev/null; python srv.py load draft_max=3 speculative=true lookup=-1 live_experts=true | cut -c1-40
for k in 1 2; do python srv.py chat human.txt 900 0 p$p-h$k; python srv.py chat longq.txt 80 0 p$p-l$k; python srv.py chat human.txt 900 0 p$p-i$k; python srv.py chat long2.txt 80 0 p$p-m$k; done; python srv.py stop >/dev/null; sleep 2
head -c 60 txt-p$p-l1.txt; echo; head -c 60 txt-p$p-m2.txt; echo; grep -E "no place|error|prompt reader|MB of the card free after the load|VRAM experts did" srv/server.log | tail -9 | cut -c12-190; done
