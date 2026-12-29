# q9.sh: a RAM pool large enough for every expert outside VRAM (pool16b's held 5,296 of 6,124, so the drive was in its times)
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; L="bash $R/lock.sh ram-experts"
LENS=1024,4096 REPS=2 $L bash $R/run.sh pool16c TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=12500 TIERLM_Q4X_PREFILL_PROF=2
echo q9 done
