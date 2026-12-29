# pair2.py REF A B: as 5080-2026-12-28-prefill/pair.py (each side against a word-by-word output of top-100 lines), with "every other word" as one more bucket, so no length can score below 0
import math,sys
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f) if l[:1].isdigit() and ':' in l}
def kl(q,p,rest):
    lo=min(p.values())-1; s=sum(math.exp(v)*(v-p.get(i,lo)) for i,v in q.items())
    if rest:
        pr=max(1e-12,1-sum(math.exp(v) for v in q.values())); qr=max(1e-12,1-sum(math.exp(p.get(i,lo)) for i in q)); s+=pr*(math.log(pr)-math.log(qr))
    return s
S,A,B=(rd(f) for f in sys.argv[1:4]); k=sorted(set(S)&set(A)&set(B))
for rest in (0,1):
    a=[kl(S[t],A[t],rest) for t in k]; b=[kl(S[t],B[t],rest) for t in k]; print('as pair.py' if not rest else 'with the rest as a bucket')
    for n,v in ((sys.argv[2],a),(sys.argv[3],b)): print('  %-16s %d lengths: mean %.4f median %.4f 90%% %.4f max %.3f, below 0 at %d'%(n,len(v),sum(v)/len(v),sorted(v)[len(v)//2],sorted(v)[len(v)*9//10],max(v),sum(x<0 for x in v)))
    d=[y-x for x,y in zip(a,b)]; m=sum(d)/len(d); se=(sum((x-m)**2 for x in d)/len(d)/(len(d)-1))**.5
    print('  second - first %+.4f (standard error %.4f); second nearer at %d of %d'%(m,se,sum(x<0 for x in d),len(d)))
