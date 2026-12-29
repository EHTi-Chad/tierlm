# ident2.sh TAG [ENV=V ...]: OLMoE 1B-7B Q4_K_M (its dense rows are Q4_K: the tiles with scale and offset), no guessing: the 100 likeliest next
# words at 30 lengths (193 to 3,006 tokens of real text) to id2-TAG.top.txt, with the stage timer's lines that say which products took which
# kernel. Two runs' files are then compared byte by byte. CTX from the environment (128K asked for first). Run it under lock.sh.
T=$1; shift; cd /c/dev/referee/integ2
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_SPEC_OFF=1 TIERLM_TEXT=C:/dev/referee/integ2/text.txt TIERLM_Q4X_PREFILL_PROF=2 "$@"
TIERLM_STEP_TOP=100 TIERLM_PROMPT_LENS=$(seq -s, 193 97 3006) bin/tierlm-logits.exe C:/dev/models/OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf 0 > id2-$T.top.txt 2> id2-$T.top.err; echo "$T rc $?"
grep -E "error|not used|tiles|whole numbers|own scales|streamed kernel|loaded|context|TIERLM_TEXT|long prompts" id2-$T.top.err | sort | uniq -c | sort -rn | cut -c1-260 | head -30
grep "dense products on tiles" id2-$T.top.err | tail -1 | cut -c1-260; wc -l < id2-$T.top.txt
