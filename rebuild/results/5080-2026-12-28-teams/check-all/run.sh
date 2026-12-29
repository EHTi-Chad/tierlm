# run.sh TAG [ENV=V ...]: one load of tierlm-logits (C:/dev/referee/check2/bin, the merged quick build of 7c5983b), 128K, f16, no guessing.
# Qwen4 NVFP4 unless MODEL=...; the experts' learned places are the same for every start (NOTE, default note-nv-base.txt; NOTE=none for other models).
# REPS set: prompt times at LENS (REPS repeat reads each). REPS unset: the 100 likeliest next words after prompts of LENS, to l-TAG.txt.
# Free RAM is sampled twice a second (ram.py of the RAM-experts builder). Logs in C:/dev/referee/check2: TAG.err, TAG.ram. Run it under lock.sh.
H=$(cd "$(dirname "$0")" && pwd); T=$1; shift; W=/c/dev/referee/check2; cd $W
M=${MODEL:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}
[ "$NOTE" = none ] || { cp /c/dev/referee/qsa/${NOTE:-note-nv-base.txt} note-$T.txt; export TIERLM_VRAM_NOTE=C:/dev/referee/check2/note-$T.txt; }
rm -f $T.ram.stop; python $H/ram.py $T.ram & RP=$!
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 "$@"
IDS=${IDS:-C:/dev/referee/qsa/ids.txt}
if [ -n "$REPS" ]; then
  TIERLM_PROMPT_LENS=${LENS:-4096,16384} TIERLM_PROMPT_REPEAT=$REPS bin/tierlm-logits.exe "$M" @$IDS > /dev/null 2> $T.err; echo "$T rc $?"
else
  TIERLM_STEP_TOP=100 TIERLM_PROMPT_LENS=${LENS:-$(seq -s, 230 57 6899)} bin/tierlm-logits.exe "$M" @$IDS > l-$T.txt 2> $T.err; echo "$T rc $? lines $(grep -c '^[0-9]' l-$T.txt) sha256 $(sha256sum l-$T.txt | cut -c1-16)"
fi
touch $T.ram.stop; wait $RP
grep -E "^time:|error|not used|second version|sparse att|isn't read|long prompts|16 tokens at a time|BF16|tiles|whole numbers|page-lock|RAM pool|locked buffers|refus|no room|staged by|VRAM: .* free now" $T.err | sort | uniq -c | sort -k2 | cut -c1-330
python $H/ramsum.py $T.ram | tee -a $T.err
