# base.sh TAG [ENV=V ...]: prompt times at LENS (REPS reads each) in one load, then the log's key lines. Qwen4 NVFP4 (or MODEL), 128K, f16, no guessing.
# The program is the copy in C:/dev/referee/integ2/bin; the experts' places are the same for every start (note-nv-base.txt). Run it under lock.sh.
T=$1; shift; cd /c/dev/referee/integ2; M=${MODEL:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}
[ -z "$MODEL" ] && { cp C:/dev/referee/qsa/note-nv-base.txt note-$T.txt; export TIERLM_VRAM_NOTE=C:/dev/referee/integ2/note-$T.txt; }
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 "$@"
TIERLM_PROMPT_LENS=${LENS:-4096,16384} TIERLM_PROMPT_REPEAT=${REPS:-3} bin/tierlm-logits.exe $M @${IDS:-C:/dev/referee/qsa/ids.txt} > ${OUT:-/dev/null} 2> $T.err; echo "$T rc $?"
grep -E "^time:|loaded|error|not used|second version|sparse att|isn't read|long prompts are|BF16|tiles|whole numbers|engine memory|^\[prefill\] [0-9]+ tokens|^\[prefill\] (DeltaNet|dense)" $T.err | cut -c1-900
