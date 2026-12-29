# q10.sh: the small card (7,150 MB) at 16,384 tokens again: with the switch on, two of four starts had read 4 to 5% slower, with it off none
# of four. Four more starts, off, on, on, off, and the whole PC's processor use every 5 seconds beside each (cpu-TAG.txt), to see whether
# another team's work on the processor is what slows a start (the experts come from RAM here).
D=$(dirname "$0"); L="bash $D/lock2.sh"; export NOTE=C:/dev/referee/checker/note-s-seed.txt TIERLM_VRAM_MB=7150 LENS=16384 REPS=3
job() { T=$1; shift; (typeperf '\Processor(_Total)\% Processor Time' -si 5 -sc 34 > /c/dev/referee/checker/cpu-$T.txt 2>&1 &); bash $D/run.sh $T "$@"; }
export -f job; export D
$L bash -c "job s-off5"
$L bash -c "job s-on5 TIERLM_Q4X_PREFILL_BF16=1"
$L bash -c "job s-on6 TIERLM_Q4X_PREFILL_BF16=1"
$L bash -c "job s-off6"
echo Q10 DONE
