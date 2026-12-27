# where.py EXACT IDS LIST...: KL(exact || engine's top list) by stretches of 100 positions, and the worst positions (plain Python)
import sys, math, os
from array import array
n=len(open(sys.argv[2]).read().replace(',',' ').split()); size=os.path.getsize(sys.argv[1])
V=size//4//n; off=size-4*n*V; print('positions',n,'vocab',V,'left over',off)
F=open(sys.argv[1],'rb')
def r(c):
    F.seek(off+4*c*V); a=array('f'); a.fromfile(F,V); return a
rows={}
for f in sys.argv[3:]:
    k=[]
    for c,l in enumerate(open(f)):
        d=dict((int(a),float(b)) for a,b in (t.split(':') for t in l.split()[1:]))
        x=r(c); m=max(x)
        if c not in rows: rows[c]=m+math.log(math.fsum(math.exp(v-m) for v in x if v>m-30))
        z=rows[c]; k.append((sum(math.exp(x[i]-z)*(x[i]-z-q) for i,q in d.items()),c,x.index(m),max(d,key=d.get),m-z))
    s=sorted(a[0] for a in k); print(f,'mean %.5f median %.5f'%(sum(s)/len(s),s[len(s)//2]))
    print('by 100:',' '.join('%.4f'%(sum(a[0] for a in k[i:i+100])/len(k[i:i+100])) for i in range(0,len(k),100)))
    print('worst (kl, position, exact first word, ours, exact logp):',[('%.3f'%a[0],)+a[1:4]+('%.2f'%a[4],) for a in sorted(k,reverse=True)[:6]])
