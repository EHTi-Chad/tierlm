import math,glob
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in(x.split(':') for x in l.split()[1:])} for l in open(f) if l[:1].isdigit() and ':' in l}
def kl(q,p): lo=min(p.values())-1; return sum(math.exp(v)*(v-p.get(i,lo)) for i,v in q.items())
S=rd('C:/dev/referee/n1227/acc-nvfp4/new-step.txt');ids=list(map(int,open('C:/dev/referee/n1227/acc-nvfp4/ids').read().split()));B=None
for n in('now','t1','t2','t3'):
    P=rd('C:/dev/referee/n1227/acc-nvfp4/t-%s.txt'%n);k=sorted(set(P)&set(S));d=[kl(S[t],P[t]) for t in k];B=B or d
    ls=[P[t].get(ids[t+1],min(P[t].values())-1)-S[t].get(ids[t+1],min(S[t].values())-1) for t in k if t+1<len(ids)]
    print('%-4s %d lengths: KL mean %.4f median %.4f worst %.3f, same first word %d, nearer than now at %d, text loss against word by word %+.3f'%(n,len(k),sum(d)/len(d),sorted(d)[len(d)//2],max(d),sum(max(S[t],key=S[t].get)==max(P[t],key=P[t].get) for t in k),sum(a<b for a,b in zip(d,B)),-sum(ls)/len(ls)))
