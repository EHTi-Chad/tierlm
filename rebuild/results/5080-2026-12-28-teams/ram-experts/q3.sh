# q3.sh: third round (see README.md)
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; L="bash $R/lock.sh ram-experts"
$L bash -c "cd $W && ./ramx_bus2.exe > bus2b.txt 2>&1"
# few experts picked, the same number of pairs: the experts' own arithmetic with little to copy
for i in one cyc16 cyc256; do NOTE=note-i8-prof.txt IDS=C:/dev/referee/ram-experts/ids_$i.txt LENS=4096 REPS=2 $L bash $R/run.sh few-$i TIERLM_Q4X_PREFILL_PROF=2; done
NOTE=note-i8-prof.txt LENS=8192,16384 REPS=2 $L bash $R/run.sh piece8k-prof TIERLM_Q4X_PREFILL_PIECE=8192 TIERLM_Q4X_PREFILL_PROF=2
NOTE=note-i8-prof.txt LENS=8192,16384 REPS=3 $L bash $R/run.sh piece8k TIERLM_Q4X_PREFILL_PIECE=8192
for c in 16384 32768; do CTX=$c LENS=4096 REPS=2 $L bash $R/run.sh ctx$c TIERLM_Q4X_PREFILL_PROF=2; done
# ring sizes again, with the timer, the default between
for r in 384 768 192 384; do NOTE=note-i8-prof.txt LENS=4096 REPS=2 $L bash $R/run.sh ringp$r-$RANDOM TIERLM_Q4X_PREFILL_RING=$r TIERLM_Q4X_PREFILL_PROF=2; done
# the 12 GB card again, whole prompts without the timer
LENS=4096,16384 REPS=2 $L bash $R/run.sh vram12000b TIERLM_VRAM_MB=12000
MODEL=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf LENS=4096 REPS=1 $L bash $R/run.sh q4km-try TIERLM_Q4X_PREFILL_PROF=2
echo q3 done
