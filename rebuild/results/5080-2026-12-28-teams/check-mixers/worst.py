# worst.py REF FILE...: each file's distance from REF (as pair.py: KL of the reference's 100 likeliest), its five worst lengths,
# and the lengths where its first word differs from the reference's. With REF "-": the files against the first one, every length.
import math,sys
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f) if l[:1].isdigit() and ':' in l}
def kl(q,p): lo=min(p.values())-1; return sum(math.exp(v)*(v-p.get(i,lo)) for i,v in q.items())
top=lambda d:max(d,key=d.get)
if sys.argv[1]=='-':
    A=rd(sys.argv[2])
    for f in sys.argv[3:]:
        B=rd(f)
        for t in sorted(set(A)&set(B)): print('%s against %s, %d tokens: KL %.4f, first word %s (%d %.3f / %d %.3f)'%(f,sys.argv[2],t+1,kl(A[t],B[t]),'same' if top(A[t])==top(B[t]) else 'DIFFERENT',top(A[t]),max(A[t].values()),top(B[t]),max(B[t].values())))
else:
    S=rd(sys.argv[1])
    for f in sys.argv[2:]:
        L=rd(f);k=sorted(set(S)&set(L));v=sorted(((kl(S[t],L[t]),t+1) for t in k),reverse=True)
        print('%-14s %d lengths, mean %.4f; worst: %s; first word differs at lengths: %s'%(f,len(k),sum(x for x,_ in v)/len(v),', '.join('%.3f at %d'%x for x in v[:5]),' '.join(str(t+1) for t in k if top(S[t])!=top(L[t])) or 'none'))
