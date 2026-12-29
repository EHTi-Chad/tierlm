# q7.sh: what q6 did not get to (its once-a-second wait had no turn for 15 minutes): how fast the reference path reads
# (the prompt reader off, TIERLM_Q4X_PREFILL=0: the reply step's kernels, 16 tokens at a time), 20,000 tokens twice.
D=$(dirname "$0"); L="bash $D/lock2.sh"; export IDS=C:/dev/referee/checker/ids-docs-raw.txt
LENS=20000 REPS=1 $L bash $D/run.sh docs-ref-time TIERLM_Q4X_PREFILL=0
echo Q7 DONE
