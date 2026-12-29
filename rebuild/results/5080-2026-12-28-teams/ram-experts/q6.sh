# q6.sh: after q5. The real app's layout (VRAM experts following: TIERLM_HOT=live) on the whole card, and the 8 GB card with its RAM experts page-locked by force
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; L="bash $R/lock.sh ram-experts"
while ! grep -q "q5 done" $W/q5.log; do sleep 5; done
LENS=1024,4096,16384 REPS=1 $L bash $R/run.sh vram16-live TIERLM_HOT=live TIERLM_Q4X_PREFILL_PROF=2
LENS=1024,4096 REPS=1 $L bash $R/run.sh vram8000-live-pin TIERLM_VRAM_MB=8000 TIERLM_HOT=live TIERLM_PIN_WEIGHTS=1 TIERLM_Q4X_PREFILL_PROF=2
echo q6 done
