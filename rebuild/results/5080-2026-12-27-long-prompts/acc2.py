import math,sys
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f) if l[:1].isdigit() and ':' in l}
S=rd('step.txt')
def kl(q,p): lo=min(p.values())-1; return sum(math.exp(v)*(v-p.get(i,lo)) for i,v in q.items())
O=rd('l-old.txt')
for f in sys.argv[1:]:
    L=rd('l-%s.txt'%f); k=sorted(set(L)&set(S)); v=[kl(S[t],L[t]) for t in k]; b=sum(kl(S[t],L[t])<kl(S[t],O[t]) for t in k if t in O); print(f,len(k),'lengths, mean %.4f median %.4f max %.4f, better than old at %d'%(sum(v)/len(v),sorted(v)[len(v)//2],max(v),b))
