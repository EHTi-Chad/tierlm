import math,sys,random
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f) if l[:1].isdigit() and ':' in l}
def kl(q,p): lo=min(p.values())-1; return sum(math.exp(v)*(v-p.get(i,lo)) for i,v in q.items())
S,A,B=(rd(f) for f in sys.argv[1:4]); k=sorted(set(S)&set(A)&set(B)); a=[kl(S[t],A[t]) for t in k]; b=[kl(S[t],B[t]) for t in k]
for n,v in ((sys.argv[2],a),(sys.argv[3],b)): print('%-16s %d lengths: mean %.4f median %.4f 90%% %.4f max %.3f'%(n,len(v),sum(v)/len(v),sorted(v)[len(v)//2],sorted(v)[len(v)*9//10],max(v)))
d=[y-x for x,y in zip(a,b)]; m=sum(d)/len(d); se=(sum((x-m)**2 for x in d)/len(d)/(len(d)-1))**.5
print('second - first %+.4f (standard error %.4f); second nearer at %d of %d; same first word as the reference: %d, %d'%(m,se,sum(x<0 for x in d),len(d),*(sum(max(S[t],key=S[t].get)==max(L[t],key=L[t].get) for t in k) for L in (A,B))))
