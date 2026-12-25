#!/bin/bash
# conns-exact.sh DIR MODEL [ENV...]: mixed steps of 4 conversations (tierlm-logits --parallel) against each one alone, word by word
D=$1; M=$2; shift 2; cd /c/dev/referee; mkdir -p $D; cd $D; LG=${LG:-C:/dev/referee/full/tierlm-logits-conns3.exe}
export TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_CTX=5120 TIERLM_LIVE_PER_LAYER=0 TIERLM_LEND_VRAM=0; for x in "$@"; do export "$x"; done
[ -s all.txt ] || TIERLM_TEXT=C:/dev/tierlm-rebuild/rebuild/referee/nemochonk/text.txt TIERLM_IDS_ONLY=1 $LG "$M" --step 1 2>/dev/null > all.txt
tr ' ' '\n' < all.txt | head -${N:-200} | tr '\n' ' ' > ids.txt
python -c "
ids=open('ids.txt').read().split(); n=len(ids)
for s in range(4): open('a%d.ids'%s,'w').write(' '.join(ids[(i+3*s)%n] for i in range(n-s)))"
for e in own:1 ggml:0; do TIERLM_OWN_CONNS=${e#*:} $LG "$M" --parallel 4 @ids.txt > ${e%:*}.txt 2> ${e%:*}.err || { echo "${e%:*} FAILED"; tail -2 ${e%:*}.err; }; done
for s in 0 1 2 3; do $LG "$M" --step @a$s.ids > a$s.txt 2> a$s.err; done
grep -hE "conversations at once" own.err | head -1
python - <<'E'
import math
def lp(l): v=[float(x) for x in l]; m=max(v); z=math.log(sum(math.exp(x-m) for x in v))+m; return [x-z for x in v]
rd=lambda f: open(f).read().split()
al=[rd('a%d.txt'%s) for s in range(4)]; V=len(al[0])
for f in ('own','ggml'):
    t=rd(f+'.txt')
    if len(t)!=4*V: print(f,'gave',len(t),'scores, not',4*V); continue
    r=[]
    for s in range(4):
        a,b=lp(al[s]),lp(t[s*V:(s+1)*V]); r.append('%.6f%s'%(sum(math.exp(x)*(x-y) for x,y in zip(a,b)),'' if a.index(max(a))==b.index(max(b)) else ' (other first word)'))
    print('%-5s KL against the same text alone:'%f,', '.join(r))
E
