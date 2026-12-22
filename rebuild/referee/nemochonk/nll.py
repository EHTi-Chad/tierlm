# scores acc.sh's lg-*.txt (run where they are) and compares them with the old engine's
import glob,math,sys,numpy as np
ids=[int(x) for x in open('ids.txt').read().split()]; R={}
for f in sorted(glob.glob('lg-*.txt')):
    L=[l.split() for l in open(f)]
    if len(L)!=len(ids): print(f,'has',len(L),'lines'); continue
    R[f[3:-4]]=[{int(a):float(b) for a,b in (x.split(':') for x in l[1:])} for l in L]
n=len(ids); print(n,'tokens')
for nm,r in R.items():
    v=np.array([r[t].get(ids[t+1],min(r[t].values())-1) for t in range(n-1)]); ok=np.array([max(r[t],key=r[t].get)==ids[t+1] for t in range(n-1)])
    for a,b,w in ((0,n-1,'all'),(0,2048,'first 2,048'),(2048,n-1,'after 2,048 (sparse)')): print('%-6s %-22s perplexity %.3f  right first word %.1f%%'%(nm,w,math.exp(-v[a:b].mean()),100*ok[a:b].mean()))
if 'old' in R:
    b=R['old']
    for nm,r in R.items():
        if nm=='old': continue
        k=np.array([sum(math.exp(lp)*(lp-r[t].get(i,min(r[t].values())-1)) for i,lp in b[t].items()) for t in range(n)]); s=np.array([max(r[t],key=r[t].get)==max(b[t],key=b[t].get) for t in range(n)])
        for a,c,w in ((0,2048,'first 2,048'),(2048,n,'after')): print('%-6s against old, %-12s mean KL %.4f median %.5f same first word %.1f%%'%(nm,w,k[a:c].mean(),np.median(k[a:c]),100*s[a:c].mean()))
