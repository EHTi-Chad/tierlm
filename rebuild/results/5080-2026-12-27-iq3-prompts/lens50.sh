#!/bin/bash
# lens50.sh TAG [ENV=V ...]: 50 prompt lengths against the saved word-by-word answer (iq3-check.sh's), one load
T="$1"; shift; cd /c/dev/referee/iq3/small || exit 1
export TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_DFLASH=0 TIERLM_MTP=0 TIERLM_HOT=live TIERLM_SPLIT=experts TIERLM_VRAM_MB=${VRAM:-7150} TIERLM_LEND_LOG=1
export TIERLM_PROMPT_LENS=$(python -c "print(','.join(str(int(70+i*(2600-70)/49)) for i in range(50)))")
env "$@" C:/dev/tierlm-rebuild/build-release/tierlm-logits.exe C:/dev/models/Qwen4-IQ3/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf @ids > l50-$T 2> l50-$T.err
python - "$T" <<'P'
import math,sys
rd=lambda f:{int(l.split()[0]):{int(a):float(b) for a,b in(t.split(':') for t in l.split()[1:])} for l in open(f) if l.strip()}
S=rd('step');R=rd('l50-'+sys.argv[1]);k=[sum(math.exp(v)*(v-B.get(i,min(B.values()))) for i,v in S[p].items()) for p,B in R.items() if p in S]
print('%s: %d lengths, mean %.4f, worst %.4f, best word the same %d'%(sys.argv[1],len(k),sum(k)/max(1,len(k)),max(k or [0]),sum(max(S[p],key=S[p].get)==max(R[p],key=R[p].get) for p in R if p in S)))
P
grep -hE "at once|16 tokens at a time|prompt reader|rror" l50-$T.err | sort | uniq -c | sort -rn | head -6 | cut -c1-200
