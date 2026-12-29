# dense.sh TAG [ENV=V ...]: Llama 3.2 3B Q8_0 (all on the card), 128K, f16, no guessing: prompt speed at 2,048 and 16,384 tokens, 3 repeat reads. Run it under lock.sh.
T=$1; shift; cd /c/dev/referee/integ2
export TIERLM_CTX=131072 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_SPEC_OFF=1 "$@"
TIERLM_PROMPT_LENS=${LENS:-2048,16384} TIERLM_PROMPT_REPEAT=3 bin/tierlm-logits.exe C:/dev/models/Llama-3.2-3B-Instruct-Q8_0.gguf @C:/dev/referee/i8-families/w/ids-llama.txt > /dev/null 2> $T.err; echo "$T rc $?"
grep -E "^time:|error|not used|tiles|whole numbers|long prompts" $T.err | cut -c1-300
