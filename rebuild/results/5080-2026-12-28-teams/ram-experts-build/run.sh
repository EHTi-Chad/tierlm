# run.sh TAG [ENV=V ...]: one load of Qwen4 NVFP4 (or MODEL=...) with tierlm-logits from BIN (default C:/dev/referee/ramx/bin; bin0: the unchanged build),
# prompt times at LENS (REPS reads each after a first). The same learned experts every start. Free RAM is sampled twice a second (ram.py).
# Logs: C:/dev/referee/ramx/TAG.err, TAG.ram
R=$(dirname "$0"); T=$1; shift; W=/c/dev/referee/ramx; cd $W
M=${MODEL:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}
[ "$NOTE" = none ] || cp /c/dev/referee/qsa/${NOTE:-note-nv-base.txt} note-$T.txt   # (NOTE=none: another model, no learned experts)
rm -f $T.ram.stop; python $R/ram.py $T.ram & RP=$!
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_VRAM_NOTE=C:/dev/referee/ramx/note-$T.txt "$@"
[ "${REPS:-2}" != 0 ] && export TIERLM_PROMPT_REPEAT=${REPS:-2}      # (REPS=0: no timing, the chances are printed: acc.sh)
TIERLM_PROMPT_LENS=${LENS:-1024,4096,16384} ${BIN:-$W/bin}/tierlm-logits.exe "$M" @${IDS:-C:/dev/referee/qsa/ids.txt} > ${OUT:-/dev/null} 2> $T.err; echo "$T rc $?"
touch $T.ram.stop; wait $RP
grep -E "^time:|loaded|error|isn't read|pinned|page-lock|RAM pool|copied from RAM|staged|refus|locked buffers|ordinary" $T.err | cut -c1-230
python $R/ramsum.py $T.ram | tee -a $T.err
