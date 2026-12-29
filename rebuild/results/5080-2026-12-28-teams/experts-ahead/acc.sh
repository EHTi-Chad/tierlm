# acc.sh TAG [ENV=V ...]: the next word's 100 likeliest words and their chances after prompts of 40 lengths (2,060 to 6,935 tokens, or LENS), one load.
# Two runs read the same when their files are the same byte for byte (sha256). Qwen4 NVFP4, 128K, f16. ALL as in base.sh. Run it under lock.sh.
T=$1; shift; cd /c/dev/referee/ahead; cp C:/dev/referee/qsa/note-nv-base.txt note-acc-$T.txt
[ "${ALL:-1}" = 1 ] && export TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_PREFILL_ATTN2=2 TIERLM_Q4X_PREFILL_GDN2=1 TIERLM_Q4X_PREFILL_I8=2
export TIERLM_CTX=131072 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/ahead/note-acc-$T.txt "$@"
TIERLM_PROMPT_LENS=${LENS:-$(seq -s, 2060 125 6950)} bin/tierlm-logits.exe C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf @C:/dev/referee/qsa/ids7k.txt > l-$T.txt 2> l-$T.err; echo "$T rc $?"
grep -E "not used|ahead of|error|RAM pool|page-lock|16 tokens at a time|loaded" l-$T.err | cut -c1-600 | head -12
echo "l-$T: $(grep -c "^[0-9]" l-$T.txt) lines, sha256 $(sha256sum l-$T.txt | cut -c1-16)"
