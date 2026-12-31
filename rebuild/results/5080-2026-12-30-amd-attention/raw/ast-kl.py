import math
def rd(p): return [dict((int(a),float(b)) for a,b in (t.split(':') for t in l.split() if t.count(':')==1 and t[0].isdigit())) for l in open(p) if ':' in l]
def kl(P,Q): return [sum(math.exp(v)*(v-B.get(i,min(B.values()))) for i,v in A.items()) for A,B in zip(P,Q)]
top=lambda D:max(D,key=D.get)
F={n:rd(n) for n in('off','on','off2','nv_attn0','nv')}
for a,b,w in(('off','off2','the same run again'),('off','on','AMD choices: plain -> new attention'),('nv_attn0','nv',"NVIDIA: plain -> its own attention"),('off','nv',"AMD plain -> NVIDIA's defaults")):
    k=kl(F[a],F[b]); s=sorted(k); n=len(k); h=n//2
    print('%-38s n %d  mean KL %.5f  median %.5f  worst %.4f | shorter half %.5f, longer half %.5f | same top word %d'%(w,n,sum(k)/n,s[h],s[-1],sum(k[:h])/h,sum(k[h:])/(n-h),sum(top(x)==top(y) for x,y in zip(F[a],F[b]))))
