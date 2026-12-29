# q4.sh: the card held to 8 GB and 12 GB (see README.md). A RAM pool needs TIERLM_HOT=live in tierlm-logits.
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; L="bash $R/lock.sh ram-experts"
while ! grep -q "q3 done" $W/q3.log; do sleep 20; done
LENS=1024,4096 REPS=1 $L bash $R/run.sh vram8000-live TIERLM_VRAM_MB=8000 TIERLM_HOT=live TIERLM_Q4X_PREFILL_PROF=2
LENS=1024,4096 REPS=1 $L bash $R/run.sh vram12000-live TIERLM_VRAM_MB=12000 TIERLM_HOT=live TIERLM_Q4X_PREFILL_PROF=2
LENS=1024,4096 REPS=1 $L bash $R/run.sh vram16-live TIERLM_HOT=live TIERLM_Q4X_PREFILL_PROF=2
echo q4 done
