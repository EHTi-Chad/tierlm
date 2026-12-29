# q7.sh: after q6. A RAM pool on the whole card, as the server had on this PC on Dec 28 (its log: 8,258 experts in an 18.2 GB pool): the prompt's experts from ordinary RAM
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; L="bash $R/lock.sh ram-experts"
while ! grep -q "q6 done" $W/q6.log; do sleep 5; done
LENS=1024,4096 REPS=1 $L bash $R/run.sh pool16 TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,22000 TIERLM_RAM_POOL_MB=18200 TIERLM_Q4X_PREFILL_PROF=2
echo q7 done
