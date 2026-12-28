# equal.py FILE : ab.py's output, new against old at the same number of words a check (least squares: ms = prompt + b * words + c * new)
import re,sys
rows=[];cur=None
for l in open(sys.argv[1]):
    m=re.match(r'(new|old), turn',l)
    if m: cur=m[1]
    m=re.match(r'\s+(\w+)\s+\d+ tok\s+([\d.]+) tok/s, ([\d.]+) ms a check, ([\d.]+) words',l)
    if m and cur: rows.append((m[1],cur,float(m[3]),float(m[4])))
P=sorted({r[0] for r in rows}); X=[[float(r[0]==p) for p in P]+[r[3],float(r[1]=='new')] for r in rows]; y=[r[2] for r in rows]; k=len(P)+2
def inv(a):
    n=len(a); a=[r[:]+[float(i==j) for j in range(n)] for i,r in enumerate(a)]
    for i in range(n):
        p=max(range(i,n),key=lambda q:abs(a[q][i])); a[i],a[p]=a[p],a[i]; d=a[i][i]; a[i]=[v/d for v in a[i]]
        for j in range(n):
            if j!=i: f=a[j][i]; a[j]=[u-f*v for u,v in zip(a[j],a[i])]
    return [r[n:] for r in a]
V=inv([[sum(x[i]*x[j] for x in X) for j in range(k)] for i in range(k)]); b=[sum(x[i]*v for x,v in zip(X,y)) for i in range(k)]; c=[sum(V[i][j]*b[j] for j in range(k)) for i in range(k)]
e=[v-sum(a*q for a,q in zip(x,c)) for x,v in zip(X,y)]; s2=sum(q*q for q in e)/(len(y)-k); old=[r[2] for r in rows if r[1]=='old']
print('%d replies; new minus old at equal words a check: %.2f ms (+- %.2f standard error) of %.2f; a word more costs %.2f ms'%(len(y),c[-1],(s2*V[-1][-1])**.5,sum(old)/len(old),c[-2]))
