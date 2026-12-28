# lens.py step.txt lens.txt [more.txt ...]: prompts of many lengths against the word-by-word reading at the same positions
import sys,math,statistics as np
def rd(f): return {int(l.split()[0]):{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f) if l[:1].isdigit() and ':' in l}
S=rd(sys.argv[1])
for f in sys.argv[2:]:
    L=rd(f); k=[]; top=0
    for t in L:
        q,p=S[t],L[t]; lo=min(p.values())-1; k.append(sum(math.exp(v)*(v-p.get(i,lo)) for i,v in q.items())); top+=max(q,key=q.get)==max(p,key=p.get)
    print('%-16s %d lengths: mean KL %.4f, median %.4f, worst %.3f, same top word %d'%(f,len(L),np.mean(k),np.median(k),max(k),top))
