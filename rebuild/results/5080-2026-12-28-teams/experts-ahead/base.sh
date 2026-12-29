# base.sh TAG [ENV=V ...]: prompt times at LENS (REPS reads each after a first) in one load, then the log's key lines. Qwen4 NVFP4, 128K, f16, no guessing.
# The program is the copy in C:/dev/referee/ahead/bin; the experts' places are the same for every start (note-nv-base.txt). Run it under lock.sh.
# ALL=1 (default): the four prompt switches on (the state this ships beside); ALL=0: off.
T=$1; shift; cd /c/dev/referee/ahead; M=${MODEL:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}
[ -z "$MODEL" ] && { cp C:/dev/referee/qsa/note-nv-base.txt note-$T.txt; export TIERLM_VRAM_NOTE=C:/dev/referee/ahead/note-$T.txt; }
[ "${ALL:-1}" = 1 ] && export TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_PREFILL_ATTN2=2 TIERLM_Q4X_PREFILL_GDN2=1 TIERLM_Q4X_PREFILL_I8=2
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 "$@"
TIERLM_PROMPT_LENS=${LENS:-4096,16384} TIERLM_PROMPT_REPEAT=${REPS:-3} bin/tierlm-logits.exe $M @${IDS:-C:/dev/referee/qsa/ids.txt} > ${OUT:-/dev/null} 2> $T.err; echo "$T rc $?"
grep -E "^time:|loaded|error|not used|ahead of|RAM pool|page-lock|isn't read|long prompts are|engine memory|16 tokens at a time|^\[prefill\] [0-9]+ tokens|^\[prefill\] [0-9.]+ GB" $T.err | cut -c1-1100
