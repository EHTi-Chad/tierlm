# dist.py FILE... : TIERLM_SPEC_DIST's lists: how often a guess would be kept if it were drawn at s x the temperature (the sum of min(p, q^(1/s))), first guesses and all tested ones
import sys,random
S=[1,.8,.7,.6,.5,.4,.3,.2,.05]
def rd(f):
    for l in open(f):
        a,b=l.split('|'); a=a.split(); i=int(a[1]); yield i,[(int(x.split(':')[0]),float(x.split(':')[1])) for x in a[5:]],{int(x.split(':')[0]):float(x.split(':')[1]) for x in b.split()}
print('%-34s %6s '%('file','guesses')+' '.join('s=%-4s'%s for s in S))
for f in sys.argv[1:]:
    R=list(rd(f))
    for nm,sel in (('first',lambda i:i==0),('all',lambda i:True)):
        r=[x for x in R if sel(x[0])]; out=[]; d=[]
        for s in S:
            v=[]
            for i,q,p in r:
                w=[max(c,1e-30)**(1/s) for _,c in q]; z=sum(w); v.append(sum(min(p.get(t,0.),x/z) for (t,_),x in zip(q,w)))
            out.append(sum(v)/len(v)); d.append(v)
        se=[ (sum((a-b)**2 for a,b in zip(v,d[0]))/len(v)-(sum(v)/len(v)-out[0])**2)**.5/len(v)**.5 for v in d]
        print('%-34s %6d '%(f.split('/')[-1][:26]+' '+nm,len(r))+' '.join('%.4f'%x for x in out)); print('%41s '%'std error of the gain'+' '.join('%.4f'%x for x in se))
