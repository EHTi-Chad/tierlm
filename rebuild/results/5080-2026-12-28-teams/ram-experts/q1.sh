# q1.sh: the first round of measurements, one lock per job (see README.md)
R=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/ram-experts; W=/c/dev/referee/ram-experts; L="bash $R/lock.sh ram-experts"
$L bash -c "cd $W && ./ramx_bus.exe > bus1.txt 2>&1; nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current --format=csv,noheader >> bus1.txt"
NOTE=note-i8-prof.txt LENS=4096,16384 REPS=2 $L bash $R/run.sh prof2 TIERLM_Q4X_PREFILL_PROF=2
NOTE=note-i8-prof.txt LENS=4096,16384 REPS=3 $L bash $R/run.sh base
NOTE=note-i8-prof.txt LENS=256,512,1024,2048,3072,4096 REPS=1 $L bash $R/run.sh lens TIERLM_Q4X_PREFILL_PROF=2
NOTE=note-i8-prof.txt LENS=4096,16384 REPS=3 $L bash $R/run.sh ring1152 TIERLM_Q4X_PREFILL_RING=1152
NOTE=note-i8-prof.txt LENS=4096,16384 REPS=3 $L bash $R/run.sh ring96 TIERLM_Q4X_PREFILL_RING=96
echo q1 done
