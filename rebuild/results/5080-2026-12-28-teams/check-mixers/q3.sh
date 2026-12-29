# q3.sh: the third queue: the card held to 7,150 MB (TIERLM_VRAM_MB, as rebuild/referee/iq3-check.sh makes an 8 GB card), tierlm-logits.
# The first run makes the placement note; every later one starts from a copy of it. Speed off, on, on, off; then accuracy at 30 lengths.
D=$(dirname "$0"); L="bash $D/lock2.sh"; export NOTE=C:/dev/referee/checker/note-s-seed.txt TIERLM_VRAM_MB=7150
LENS=4096 REPS=1 $L bash $D/run.sh s-seed; cp /c/dev/referee/checker/note-s-seed.txt /c/dev/referee/checker/note-s-seed-after.txt
LENS=4096,16384 REPS=3 $L bash $D/run.sh s-off1
LENS=4096,16384 REPS=3 $L bash $D/run.sh s-on1 TIERLM_Q4X_PREFILL_BF16=1
LENS=4096,16384 REPS=3 $L bash $D/run.sh s-on2 TIERLM_Q4X_PREFILL_BF16=1
LENS=4096,16384 REPS=3 $L bash $D/run.sh s-off2
export IDS=C:/dev/referee/qsa/ids7k.txt
LENS=$(seq -s, 230 228 6899) $L bash $D/run.sh s-off
LENS=$(seq -s, 230 228 6899) $L bash $D/run.sh s-on TIERLM_Q4X_PREFILL_BF16=1
echo Q3 DONE
