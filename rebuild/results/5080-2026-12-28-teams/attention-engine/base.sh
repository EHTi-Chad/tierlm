# base.sh TAG [ENV=V ...]: prompt times at LENS (REPS reads each) in one load, then the log's key lines. Qwen4 NVFP4, 128K, f16, no guessing.
# The program is the copy in C:/dev/referee/attention/bin; the experts' places are the same for every start (note-nv-base.txt). Run it under lock.sh.
T=$1; shift; cd /c/dev/referee/attention; cp C:/dev/referee/qsa/note-nv-base.txt note-$T.txt
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_VRAM_NOTE=C:/dev/referee/attention/note-$T.txt "$@"
TIERLM_PROMPT_LENS=${LENS:-4096,16384} TIERLM_PROMPT_REPEAT=${REPS:-3} bin/tierlm-logits.exe C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf @${IDS:-C:/dev/referee/qsa/ids.txt} > /dev/null 2> $T.err; echo "$T rc $?"
grep -E "^time:|loaded|error|sparse att|isn't read|long prompts are|BF16|^\[prefill\] [0-9]+ tokens" $T.err | cut -c1-900
