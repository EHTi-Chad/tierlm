import sys,math
# mean over 50-position stretches of the KL between two top-100 lists files (P first): over P's list, missing in Q: its smallest
def rd(p): return [dict((int(a),float(b)) for a,b in (t.split(':') for t in l.split()[1:])) for l in open(p)]
P=rd(sys.argv[1]); out=[]
for q in sys.argv[2:]:
    Q=rd(q); k=[sum(math.exp(v)*(v-B.get(i,min(B.values()))) for i,v in A.items()) for A,B in zip(P,Q)]
    print('%-14s'%q,' '.join('%.3f'%(sum(k[i:i+100])/len(k[i:i+100])) for i in range(0,len(k),100)))
