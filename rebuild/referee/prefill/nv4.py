# nv4.py ids.all step.txt l-*.txt: each reader's next-word chances against word by word, and against the text's own next word
import sys,math
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f) if l[:1].isdigit() and ':' in l}
ids=[int(x) for x in open(sys.argv[1])]; S=rd(sys.argv[2]); F=[(f,rd(f)) for f in sys.argv[3:]]
pos=sorted(set.intersection(set(S),*(set(L) for _,L in F)))
pos=[t for t in pos if t+1<len(ids)]; med=lambda v: sorted(v)[len(v)//2]
def nll(L,t): p=L[t]; return -p.get(ids[t+1],min(p.values())-1)
print(len(pos),'prompt lengths'); print('%-14s text loss %.3f'%('word by word',sum(nll(S,t) for t in pos)/len(pos)))
for f,L in F:
    k=[]; top=0
    for t in pos:
        q,p=S[t],L[t]; lo=min(p.values())-1; k.append(sum(math.exp(v)*(v-p.get(i,lo)) for i,v in q.items())); top+=max(q,key=q.get)==max(p,key=p.get)
    d=[nll(L,t)-nll(S,t) for t in pos]; m=sum(d)/len(d); se=math.sqrt(sum((x-m)**2 for x in d)/max(1,len(d)-1)/len(d))
    print('%-14s text loss %.3f (%+.3f, give or take %.3f)  mean KL %.4f  median %.4f  worst %.3f  same top word %.0f%%'%(f[2:-4],sum(nll(L,t) for t in pos)/len(pos),m,se,sum(k)/len(k),med(k),max(k),100*top/len(pos)))
