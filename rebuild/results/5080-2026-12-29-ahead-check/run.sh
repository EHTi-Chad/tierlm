# run.sh TAG [ENV=V ...]: one load of tierlm-logits (the 0.9.16 code), 128K, f16, no guessing. REPS set: prompt times at LENS; unset: the 100 likeliest next
# words after prompts of LENS, to l-TAG.txt (same bytes = same output). The same learned places every start; NOTE=none for another model. Under lock.sh.
H=$(cd "$(dirname "$0")" && pwd); T=$1; shift; cd /c/dev/referee/check-ahead
M=${MODEL:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}
[ "$NOTE" = none ] || { cp /c/dev/referee/qsa/note-nv-base.txt note-$T.txt; export TIERLM_VRAM_NOTE=C:/dev/referee/check-ahead/note-$T.txt; }
bash $H/busy.sh; rm -f $T.ram.stop; python $H/ram.py $T.ram & RP=$!
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 "$@"
if [ -n "$REPS" ]; then
  TIERLM_PROMPT_LENS=${LENS:-4096,16384} TIERLM_PROMPT_REPEAT=$REPS bin/tierlm-logits.exe "$M" @${IDS:-C:/dev/referee/qsa/ids.txt} > /dev/null 2> $T.err; echo "$T rc $?"
else
  TIERLM_STEP_TOP=100 TIERLM_PROMPT_LENS=${LENS:-$(seq -s, 2060 125 6950)} bin/tierlm-logits.exe "$M" @${IDS:-C:/dev/referee/qsa/ids7k.txt} > l-$T.txt 2> $T.err; echo "$T rc $? lines $(grep -c '^[0-9]' l-$T.txt) sha256 $(sha256sum l-$T.txt | cut -c1-16)"
fi
touch $T.ram.stop; wait $RP
grep -E "^time:|error|ahead of|page-lock|RAM pool|16 tokens at a time|locked buffers|refus|loaded" $T.err | cut -c1-420 | head -24
python $H/ramsum.py $T.ram; bash $H/busy.sh
