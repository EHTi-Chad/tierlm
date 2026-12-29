# ident.sh TAG [ENV=V ...]: a dense Q8_0 model (Llama 3.2 3B), 128K, f16, no guessing: every logit after a 3,000-token prompt (two pieces) to
# id-TAG.full.txt, and the 100 likeliest next words at 30 lengths (193 to 3,006) to id-TAG.top.txt. Two runs' files are then compared byte by byte (cmp).
# The stage timer is on in the first run for the lines that say which products took which kernel. Run it under lock.sh.
T=$1; shift; cd /c/dev/referee/integ2; M=C:/dev/models/Llama-3.2-3B-Instruct-Q8_0.gguf
python -c "open('ids-llama-3000.txt','w').write(' '.join(open('C:/dev/referee/i8-families/w/ids-llama.txt').read().split()[:3000]))"
export TIERLM_CTX=131072 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_SPEC_OFF=1 "$@"
TIERLM_Q4X_PREFILL_PROF=2 bin/tierlm-logits.exe $M @ids-llama-3000.txt > id-$T.full.txt 2> id-$T.full.err; echo "$T full rc $?"
TIERLM_STEP_TOP=100 TIERLM_PROMPT_LENS=$(seq -s, 193 97 3006) bin/tierlm-logits.exe $M @C:/dev/referee/i8-families/w/ids-llama.txt > id-$T.top.txt 2> id-$T.top.err; echo "$T top rc $?"
grep -E "error|not used|tiles|whole numbers|^\[prefill\] (dense|.*own scales|.*streamed kernel)|loaded" id-$T.full.err | sort | uniq -c | cut -c1-300
wc -l id-$T.full.txt id-$T.top.txt | head -2
