import sys,math
def rd(p): return {int(l.split()[0]):{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(p) if ':' in l}
a,b=rd(sys.argv[1]),rd(sys.argv[2]); ks=[k for k in b if k in a]; kl=[]; same=0
for k in ks:
    p,q=a[k],b[k]; lo=min(q.values())-1; kl.append(sum(math.exp(v)*(v-q.get(i,lo)) for i,v in p.items())); same+=max(p,key=p.get)==max(q,key=q.get)
print(len(ks),'positions: mean KL %.5f, worst %.4f, same first word %.1f%%'%(sum(kl)/len(ks),max(kl),100*same/len(ks)))
