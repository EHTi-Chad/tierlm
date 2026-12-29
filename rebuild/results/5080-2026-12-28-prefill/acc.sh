# acc.sh TAG EXE [ENV=V ...]: 40 prompt lengths past 2,048 against word by word (step.txt)
T=$1; LG=$2; shift 2; cd /c/dev/referee/qsa; cp -n note-nv-base.txt note-acc.txt
export TIERLM_CTX=131072 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/qsa/note-acc.txt "$@"
TIERLM_PROMPT_LENS=${LENS:-$(seq -s, 2060 125 6950)} $LG C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf @ids7k.txt > l-$T.txt 2> l-$T.err; echo "$T rc $?"
grep -E "sparse att|error" l-$T.err | head -3
