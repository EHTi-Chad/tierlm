import sys
def rd(p): return [dict((int(a),float(b)) for a,b in (t.split(':') for t in l.split()[1:])) for l in open(p)]
for f in sys.argv[1:]:
    a,b=rd(f+'.old'),rd(f+'.new'); d=[abs(x[k]-y[k]) for x,y in zip(a,b) for k in x if k in y]
    print(f[4:],len(a),len(b),'largest difference %.6f'%max(d or [-1]),'same first',sum(max(x,key=x.get)==max(y,key=y.get) for x,y in zip(a,b)))
