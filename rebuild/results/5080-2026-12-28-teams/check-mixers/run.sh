# run.sh TAG [ENV=V ...]: one load of tierlm-logits, Qwen4 NVFP4, 128K, f16, no guessing. From the builder's base.sh and acc.sh, with more to choose:
#   LENS=a,b,..   prompt lengths            IDS=file     the tokens (default C:/dev/referee/qsa/ids.txt)
#   REPS=n        time each length n times after a first read (output: TAG.err); without REPS the next word's 100 likeliest
#                 are printed for each length (output: l-TAG.txt, l-TAG.err), to compare with pair.py
#   BIN=bin|bin0  the build with the change, or the one before it
#   NOTE=file     the placement note to start from (default the builder's note-nv-base.txt; a file that isn't there: made by this run)
# Run under lock.sh.
T=$1; shift; cd /c/dev/referee/checker
N=${NOTE:-C:/dev/referee/qsa/note-nv-base.txt}; [ -f "$N" ] && cp "$N" note-$T.txt
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_VRAM_NOTE=C:/dev/referee/checker/note-$T.txt "$@"
M=C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf
if [ -n "$REPS" ]; then
  TIERLM_PROMPT_LENS=$LENS TIERLM_PROMPT_REPEAT=$REPS ${BIN:-bin}/tierlm-logits.exe $M @${IDS:-C:/dev/referee/qsa/ids.txt} > /dev/null 2> $T.err; echo "$T rc $?"
  grep -E "^time:|error|isn't read|long prompts are|16 tokens at a time|BF16|not used|VRAM: .* free now|no room" $T.err | cut -c1-260
else
  TIERLM_STEP_TOP=100 TIERLM_PROMPT_LENS=$LENS ${BIN:-bin}/tierlm-logits.exe $M @${IDS:-C:/dev/referee/qsa/ids.txt} > l-$T.txt 2> l-$T.err; echo "$T rc $?"
  grep -E "error|isn't read|long prompts are|16 tokens at a time|BF16|not used|VRAM: .* free now|no room" l-$T.err | cut -c1-260; grep -c "^[0-9]" l-$T.txt
fi
