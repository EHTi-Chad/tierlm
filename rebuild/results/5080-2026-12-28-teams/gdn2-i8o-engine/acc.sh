# acc.sh TAG [ENV=V ...]: the next word's chances after prompts of 118 lengths (230 to 6,899 tokens, or LENS), to set against word by word
# (C:/dev/referee/qsa/step.txt) with pair.py. Qwen4 NVFP4, 128K, f16. Run it under lock.sh.
T=$1; shift; cd /c/dev/referee/integ2; cp C:/dev/referee/qsa/note-nv-base.txt note-acc-$T.txt
export TIERLM_CTX=131072 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/integ2/note-acc-$T.txt "$@"
TIERLM_PROMPT_LENS=${LENS:-$(seq -s, 230 57 6899)} bin/tierlm-logits.exe C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf @C:/dev/referee/qsa/ids7k.txt > l-$T.txt 2> l-$T.err; echo "$T rc $?"
grep -E "not used|second version|sparse att|error|BF16|tiles|whole numbers" l-$T.err | head -8; grep -c "^[0-9]" l-$T.txt
