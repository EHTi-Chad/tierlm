# acc.py (in a folder of acc.sh): perplexity word by word, and the distance (KL) between builds, and of prompts from word by word
import math,os
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in(x.split(':') for x in l.split()[1:])} for l in open(f) if l[:1].isdigit() and ':' in l} if os.path.exists(f) else {}
ids=[int(x) for x in open('ids').read().split()]
def kl(q,p): lo=min(p.values())-1; return sum(math.exp(v)*(v-p.get(i,lo)) for i,v in q.items())
S={k:rd(k+'-step.txt') for k in('new','old','dec22')}
print(os.path.basename(os.getcwd()))
for k,R in S.items():
    n=[t for t in R if t+1<len(ids)]
    if n: v=[R[t].get(ids[t+1],min(R[t].values())-1) for t in n]; print('  %-6s word by word: %d words, perplexity %.3f, right first word %.1f%%'%(k,len(n),math.exp(-sum(v)/len(v)),100*sum(max(R[t],key=R[t].get)==ids[t+1] for t in n)/len(n)))
for a,b in(('old','new'),('dec22','new')):
    k=sorted(set(S[a])&set(S[b]))
    if k: d=[kl(S[a][t],S[b][t]) for t in k]; print('  word by word, %s against %s: mean KL %.4f median %.5f, same first word %.1f%%'%(b,a,sum(d)/len(d),sorted(d)[len(d)//2],100*sum(max(S[a][t],key=S[a][t].get)==max(S[b][t],key=S[b][t].get) for t in k)/len(k)))
for b in('new','old'):
    P=rd(b+'-prompt.txt'); k=sorted(set(P)&set(S[b]))
    if k: d=[kl(S[b][t],P[t]) for t in k]; print('  prompts of %s against its word by word: %d lengths, mean KL %.4f median %.4f max %.4f (at %d), past 2,048: %.4f'%(b,len(k),sum(d)/len(d),sorted(d)[len(d)//2],max(d),k[d.index(max(d))]+1,(lambda e:sum(e)/max(1,len(e)))([x for x,t in zip(d,k) if t>=2048])))
