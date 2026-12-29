# q2.sh: second round, after q1 (see README.md)
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; L="bash $R/lock.sh ram-experts"
while ! grep -q "q1 done" $W/q1.log; do sleep 20; done
$L bash -c "cd $W && ./ramx_bus2.exe > bus2.txt 2>&1"
NOTE=note-i8-prof.txt IDS=C:/dev/referee/ram-experts/ids16k.txt $L bash $R/run.sh routing TIERLM_SHOW_ROUTING=1
for v in 14000 12000 10000 8000; do LENS=4096 REPS=2 $L bash $R/run.sh vram$v TIERLM_VRAM_MB=$v TIERLM_Q4X_PREFILL_PROF=2; done
for c in 16384 32768; do CTX=$c LENS=4096 REPS=2 $L bash $R/run.sh ctx$c TIERLM_Q4X_PREFILL_PROF=2; done
NOTE=note-i8-prof.txt LENS=8192,16384 REPS=2 $L bash $R/run.sh piece8k-prof TIERLM_Q4X_PREFILL_PIECE=8192 TIERLM_Q4X_PREFILL_PROF=2
NOTE=note-i8-prof.txt LENS=8192,16384 REPS=3 $L bash $R/run.sh piece8k TIERLM_Q4X_PREFILL_PIECE=8192
MODEL=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf LENS=4096 REPS=1 $L bash $R/run.sh q4km-try TIERLM_Q4X_PREFILL_PROF=2
echo q2 done
