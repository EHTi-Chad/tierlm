# base.sh TAG [ENV=V ...]: prompt times at LENS (REPS reads each) in one load. Qwen4 NVFP4, 128K (or CTX), f16, no guessing.
# BIN=bin (the build with the change; default) or bin0 (the build before it). From the builder's base.sh. Run under lock.sh.
T=$1; shift; cd /c/dev/referee/checker; cp C:/dev/referee/qsa/note-nv-base.txt note-$T.txt
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_VRAM_NOTE=C:/dev/referee/checker/note-$T.txt "$@"
TIERLM_PROMPT_LENS=${LENS:-4096,16384} TIERLM_PROMPT_REPEAT=${REPS:-3} ${BIN:-bin}/tierlm-logits.exe C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf @${IDS:-C:/dev/referee/qsa/ids.txt} > ${OUT:-/dev/null} 2> $T.err; echo "$T rc $?"
grep -E "^time:|error|isn't read|long prompts are|BF16|not used" $T.err | cut -c1-300
