# q5.sh: what q3 and q4 had left when they were stopped at 01:15 (after 22 minutes without the lock: two other queues took it in turn; this one asks every 2 s, after 10 s also lost every turn)
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; export LOCK_POLL=2; L="bash $R/lock.sh ram-experts"
LENS=4096,16384 REPS=2 $L bash $R/run.sh vram12000b TIERLM_VRAM_MB=12000
LENS=1024,4096 REPS=1 $L bash $R/run.sh vram8000-live TIERLM_VRAM_MB=8000 TIERLM_HOT=live TIERLM_Q4X_PREFILL_PROF=2
MODEL=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf LENS=4096 REPS=1 $L bash $R/run.sh q4km-try TIERLM_Q4X_PREFILL_PROF=2
LENS=1024,4096 REPS=1 $L bash $R/run.sh vram12000-live TIERLM_VRAM_MB=12000 TIERLM_HOT=live TIERLM_Q4X_PREFILL_PROF=2
echo q5 done
