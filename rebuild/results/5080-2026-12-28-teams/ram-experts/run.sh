# run.sh TAG [ENV=V ...]: one load of Qwen4 NVFP4 (or MODEL=...), prompt times at LENS (REPS reads each after a first), from C:/dev/referee/ram-experts/bin.
# Same learned experts every start (note-nv-base.txt copied). Logs: C:/dev/referee/ram-experts/TAG.err
T=$1; shift; W=/c/dev/referee/ram-experts; cd $W
M=${MODEL:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}
[ -n "$NOTE" ] && cp /c/dev/referee/qsa/$NOTE note-$T.txt
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_VRAM_NOTE=C:/dev/referee/ram-experts/note-$T.txt "$@"
TIERLM_PROMPT_LENS=${LENS:-4096,16384} TIERLM_PROMPT_REPEAT=${REPS:-2} $W/bin/tierlm-logits.exe "$M" @${IDS:-C:/dev/referee/qsa/ids.txt} > /dev/null 2> $T.err; echo "$T rc $?"
grep -E "^time:|loaded|error|isn't read|long prompts|pinned|RAM pool|copied from RAM|refus" $T.err | cut -c1-200
