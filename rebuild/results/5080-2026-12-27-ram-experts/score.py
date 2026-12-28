import math,sys
ids=[int(x) for x in open('ids.txt').read().split()]
R={n:[{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f'lg-{n}.txt')] for n in sys.argv[1:]}
N=len(ids); b=R[sys.argv[1]]
for n,r in R.items():
    v=[r[t].get(ids[t+1],min(r[t].values())-1) for t in range(N-1)]
    k=sorted(sum(math.exp(p)*(p-r[t].get(i,min(r[t].values()))) for i,p in b[t].items()) for t in range(N))
    s=sum(max(r[t],key=r[t].get)==max(b[t],key=b[t].get) for t in range(N))
    print(f'{n:11s} perplexity {math.exp(-sum(v)/len(v)):.4f}  from {sys.argv[1]}: mean {sum(k)/N:.5f} median {k[N//2]:.5f} worst {k[-1]:.3f}, same first word {100*s/N:.1f}%')
