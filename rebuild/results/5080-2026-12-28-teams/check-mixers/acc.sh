# acc.sh TAG [ENV=V ...]: the next word's chances after prompts of 118 lengths (230 to 6,899 tokens, or LENS), to set against
# word by word (C:/dev/referee/qsa/step.txt) with pair.py. Qwen4 NVFP4, 128K, f16. BIN=bin or bin0. From the builder's acc.sh. Run under lock.sh.
T=$1; shift; cd /c/dev/referee/checker; cp C:/dev/referee/qsa/note-nv-base.txt note-acc-$T.txt
export TIERLM_CTX=131072 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/checker/note-acc-$T.txt "$@"
TIERLM_PROMPT_LENS=${LENS:-$(seq -s, 230 57 6899)} ${BIN:-bin}/tierlm-logits.exe C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf @C:/dev/referee/qsa/ids7k.txt > l-$T.txt 2> l-$T.err; echo "$T rc $?"
grep -E "sparse att|error|BF16|not used|whole numbers|I8" l-$T.err | head -6 | cut -c1-300; grep -c "^[0-9]" l-$T.txt
