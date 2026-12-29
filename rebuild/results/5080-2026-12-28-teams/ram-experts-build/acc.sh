# acc.sh TAG [ENV=V ...]: the next-word chances (the 100 likeliest, TIERLM_STEP_TOP) after prompts of 40 lengths, 2,060 to 6,935 tokens, in one load: the
# measurement agent's accuracy script (C:/dev/referee/qsa/acc.sh) with this folder's programs and its own files. The lines go to C:/dev/referee/ramx/acc-TAG.txt;
# two runs read the same when their files are the same byte for byte (cmp.sh).
R=$(dirname "$0"); T=$1; shift; W=/c/dev/referee/ramx; cd $W
OUT=$W/acc-$T.txt IDS=C:/dev/referee/qsa/ids7k.txt LENS=${LENS:-$(seq -s, 2060 125 6950)} REPS=0 bash $R/run.sh acc-$T TIERLM_STEP_TOP=100 "$@" | grep -E "rc |page-lock|RAM pool|refus|free RAM|error|STAGE|pinned" | cut -c1-200
grep -E "staged by|from page-locked" acc-$T.err | tail -1
echo "acc-$T: $(wc -l < acc-$T.txt) lines, sha256 $(sha256sum acc-$T.txt | cut -c1-16)"
