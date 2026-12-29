# q8.sh: a RAM pool again, with less RAM made believe (q7's run made no pool, so it only repeated vram16-live)
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; L="bash $R/lock.sh ram-experts"
LENS=1024,4096 REPS=1 $L bash $R/run.sh pool16b TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=9000 TIERLM_Q4X_PREFILL_PROF=2
echo q8 done
