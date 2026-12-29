# rows.py FILE... : TIERLM_SPEC_ROWS's lists. Do the words that came out follow the model's own chances? Each file by itself, so it needs no second run to compare with.
# z near 0 (within 2 or 3): yes. best: how often the likeliest word came, against its chance; logp: the words' log chance against what the lists promise.
# Then, for the places seen most often with a real choice: the likeliest words' chances in plain steps (0 guesses) and in checks with guesses: does the model itself say something else there?
import sys,math,collections
def rd(f):
    for l in open(f):
        a=l.split(); yield int(a[0]),int(a[1]),int(a[2]),int(a[3]),int(a[4]),[(int(t),float(c)) for t,c in (x.split(':') for x in a[5:])]
R={f:list(rd(f)) for f in sys.argv[1:]}
for f,r in R.items():
    print('\n'+f.split('/')[-1],len(r),'words')
    for nm,sel in (('all',lambda k,i:True),('plain steps',lambda k,i:k==0),('guess rows',lambda k,i:i<k),('after the last guess',lambda k,i:k and i==k)):
        b=bv=l=lv=0.0;n=0;miss=0
        for P,k,i,x,t,p in r:
            if not sel(k,i) or len(p)<2: continue
            z=sum(c for _,c in p); p=[(w,c/z) for w,c in p]; d=dict(p); n+=1
            if t not in d: miss+=1; continue
            w,m=max(p,key=lambda e:e[1]); b+=(t==w)-m; bv+=m*(1-m)
            e=sum(c*math.log(c) for _,c in p if c>0); l+=math.log(d[t])-e; lv+=sum(c*math.log(c)**2 for _,c in p if c>0)-e*e
        if n: print('  %-22s %6d with a choice; best z = %+.2f, logp z = %+.2f, words outside the list %d'%(nm,n,b/bv**.5 if bv else 0,l/lv**.5 if lv else 0,miss))
G=collections.defaultdict(lambda:collections.defaultdict(list))
for f,r in R.items():
    for P,k,i,x,t,p in r:
        if len(p)>1: G[(P,x)][(f.split('/')[-1],'plain' if k==0 else 'width %d'%(k+1))].append(dict(p))
for key,g in sorted(G.items(),key=lambda e:-sum(map(len,e[1].values())))[:6]:
    al=[d for v in g.values() for d in v]; m=collections.Counter()
    for d in al: m.update(d)
    top=[t for t,_ in m.most_common(4)]
    if m[top[0]]/len(al)>.9: continue
    print('\nplace %d after token %d; tokens %s'%(key[0],key[1],top))
    for a,v in sorted(g.items()): print('   %-24s %5d times: '%('%s, %s'%a,len(v))+'  '.join('%.3f (%.3f)'%((lambda s:(sum(s)/len(s),(sum((y-sum(s)/len(s))**2 for y in s)/len(s))**.5))([d.get(t,0.) for d in v])) for t in top))
