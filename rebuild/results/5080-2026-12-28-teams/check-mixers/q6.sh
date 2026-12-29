# q6.sh: after the next word at 81,951 tokens of a text given twice came out 0.44 apart between off and on (q2): the place or the switch?
# A real text of 86,918 tokens (the repo's docs, tokens made by tierlm-logits with TIERLM_TEXT and TIERLM_IDS_ONLY, no model loaded):
# the next word at 16 lengths from 20,000 to 86,000, switch off, on, and the whole-number kernel instead (another rounding of about the
# same size); then how long the reference takes: the prompt reader off (TIERLM_Q4X_PREFILL=0), so the reply step's kernels read it.
D=$(dirname "$0"); L="bash $D/lock.sh"; export IDS=C:/dev/referee/checker/ids-docs-raw.txt
LENS=$(seq -s, 20000 4400 86000) $L bash $D/run.sh docs-off
LENS=$(seq -s, 20000 4400 86000) $L bash $D/run.sh docs-on TIERLM_Q4X_PREFILL_BF16=1
LENS=$(seq -s, 20000 4400 86000) $L bash $D/run.sh docs-i8 TIERLM_Q4X_PREFILL_I8=1
LENS=20000 REPS=1 $L bash $D/run.sh docs-ref-time TIERLM_Q4X_PREFILL=0
echo Q6 DONE
