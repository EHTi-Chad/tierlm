import math,sys
def rd(f):
    r={}
    for l in open(f):
        p=l.split()
        if len(p)>1 and ':' in p[1]: r[int(p[0])]={int(a):float(b) for a,b in(x.split(':') for x in p[1:])}
    return r
def kl(A,B): lo=min(B.values()); return sum(math.exp(v)*(v-B.get(i,lo)) for i,v in A.items())
for a,b in (x.split('/') for x in sys.argv[1:]):
    A,B=rd(a+'.txt'),rd(b+'.txt'); k=sorted(set(A)&set(B)); v=sorted(kl(A[t],B[t]) for t in k)
    if k: print('%-20s %3d lengths: mean %.4f median %.4f worst %.4f, same first word %d'%(a+' v '+b,len(k),sum(v)/len(v),v[len(v)//2],v[-1],sum(max(A[t],key=A[t].get)==max(B[t],key=B[t].get) for t in k)))
