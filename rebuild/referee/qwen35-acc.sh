#!/bin/bash
# qwen35-acc.sh DIR MODEL.gguf: Qwen3.5 to 3.8 on the new engine: 1,536 words of nemochonk/text.txt word by word, against the app's prompt reader (ggml's
# graph) after 300, 900 and 1,536 of them. DIR: a folder in C:/dev/referee/qwen35-data. Uses the graphics card.
W=C:/dev/referee/qwen35-data; mkdir -p "$W/$1"; cd "$W/$1" || exit 1; M=$2
LG=C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe
export TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0 TIERLM_CTX=8192 TIERLM_TIMING=1 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0
[ -s all.txt ] || TIERLM_TEXT=C:/dev/tierlm-rebuild/rebuild/referee/nemochonk/text.txt TIERLM_IDS_ONLY=1 $LG "$M" --step 1 2>/dev/null > all.txt
tr ' ' '\n' < all.txt | head -1536 | tr '\n' ' ' > ids.txt
TIERLM_STEP_TOP=40 $LG "$M" --step @ids.txt > lg-new.txt 2> lg-new.err; echo "step rc=$? lines $(wc -l < lg-new.txt)"; grep -E 'engine|error|time' lg-new.err | cut -c1-230
for n in 300 900 1536; do tr ' ' '\n' < ids.txt | head -$n | tr '\n' ' ' > p$n.ids; $LG "$M" @p$n.ids > p$n.txt 2> p$n.err || tail -3 p$n.err; done
python - <<'P'
import math,numpy as np
ids=[int(x) for x in open('ids.txt').read().split()]; L=[l.split() for l in open('lg-new.txt')]
r=[{int(a):float(b) for a,b in (x.split(':') for x in l[1:])} for l in L]; n=len(r)
v=[r[t].get(ids[t+1],min(r[t].values())-1) for t in range(n-1)]
print('perplexity %.3f, right first word %.1f%%'%(math.exp(-np.mean(v)),100*np.mean([max(r[t],key=r[t].get)==ids[t+1] for t in range(n-1)])))
for k in (300,900,1536):
    p=np.array([float(x) for x in open('p%d.txt'%k)]); p-=p.max(); p-=math.log(np.exp(p).sum()); q=r[k-1]
    print('after %4d tokens: KL step/prompt reader %.5f, top 3 step %s prompt %s'%(k,sum(math.exp(v)*(v-p[i]) for i,v in q.items()),sorted(q,key=q.get)[::-1][:3],p.argsort()[::-1][:3].tolist()))
P
