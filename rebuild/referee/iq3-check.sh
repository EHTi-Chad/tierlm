#!/bin/bash
# iq3-check.sh MODEL.gguf OUTDIR [LG]: are prompts read at once right with IQ1 to IQ3 experts (TIERLM_Q4X_PREFILL_IQ=1)? Uses the graphics card.
# Qwen4 or Flash-Next, the card held to VRAM MB (7150), experts in VRAM and RAM. The measure: a text word by word (the reply's kernels, checked before), against the
# same text's first n tokens read as a prompt: 16 at a time (IQ=0, what we had: the yardstick) and at once, 2,048 to 256 tokens a piece. LG: tierlm-logits.exe, a full build.
# ("quick" builds leave the IQ types out.) Prints the distance (KL) at each length. Good: at once about as near as 16 at a time, at every length and size.
D="$(cd "$(dirname "$0")" && pwd -W)"; M="$1"; mkdir -p "$2"; LG=${3:-$D/../../build-release/tierlm-logits.exe}; cd "$2" || exit 1
export TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_DFLASH=0 TIERLM_MTP=0 TIERLM_HOT=live TIERLM_SPLIT=experts TIERLM_VRAM_MB=${VRAM:-7150}
[ -s ids ] || TIERLM_TEXT=$D/nemochonk/text.txt TIERLM_IDS_ONLY=1 "$LG" "$M" --step 1 2>ids.err | tr -s ' \n' ' ' | cut -d' ' -f1-3000 > ids
[ "$(wc -w < ids)" -ge 2500 ] || { echo "no token numbers: see ids.err"; exit 1; }
[ "$(wc -l < step 2>/dev/null || echo 0)" -ge 2500 ] || "$LG" "$M" --step @ids > step 2> step.err
export TIERLM_PROMPT_LENS=17,33,64,100,129,200,256,300,512,700,1000,1024,1500,2048,2100,2500
"$LG" "$M" @ids > by16 2> by16.err
for n in 2048 1024 512 256; do TIERLM_Q4X_PREFILL_IQ=1 TIERLM_Q4X_PREFILL_MAX=$n "$LG" "$M" @ids > at$n 2> at$n.err; done
grep -hiE "at once|refus|error|can't" by16.err at*.err | sort | uniq -c | cut -c1-200
python - <<'P'
import math
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in(t.split(':') for t in l.split()[1:])} for l in open(f) if l.strip()}
S=rd('step');F=['by16','at2048','at1024','at512','at256'];R={f:rd(f) for f in F};N=sorted(R['by16'])
kl=lambda A,B:sum(math.exp(v)*(v-B.get(i,min(B.values()))) for i,v in A.items())
print('%8s'%'tokens',*('%8s'%f for f in F))
for p in N:print('%8d'%(p+1),*('%8.4f'%kl(S[p],R[f][p]) if p in S and p in R[f] else '       -' for f in F))
print('%8s'%'mean',*('%8.4f'%(sum(kl(S[p],R[f][p]) for p in N if p in S and p in R[f])/max(1,len(N))) for f in F))
P
