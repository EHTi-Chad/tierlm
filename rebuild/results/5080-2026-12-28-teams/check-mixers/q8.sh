# q8.sh: the reference for three long lengths of the real text where off and on lie furthest apart (33,200, 55,200 and 77,200 tokens):
# the prompt reader off (TIERLM_Q4X_PREFILL=0), 283 tok/s, so about 10 minutes. Then the small card (7,150 MB) once more at 16,384 tokens,
# on and off, because the second start with the switch on had read 4% slower there.
D=$(dirname "$0"); L="bash $D/lock2.sh"
IDS=C:/dev/referee/checker/ids-docs-raw.txt LENS=33200,55200,77200 $L bash $D/run.sh docs-ref TIERLM_Q4X_PREFILL=0
export NOTE=C:/dev/referee/checker/note-s-seed.txt TIERLM_VRAM_MB=7150
LENS=16384 REPS=3 $L bash $D/run.sh s-on3 TIERLM_Q4X_PREFILL_BF16=1
LENS=16384 REPS=3 $L bash $D/run.sh s-off3
LENS=16384 REPS=3 $L bash $D/run.sh s-off4
LENS=16384 REPS=3 $L bash $D/run.sh s-on4 TIERLM_Q4X_PREFILL_BF16=1
echo Q8 DONE
