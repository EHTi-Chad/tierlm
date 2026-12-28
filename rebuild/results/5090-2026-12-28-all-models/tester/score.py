# score.py NAME [exact file (npy or raw float32) ]: OFF and ON against exact and against each other; whole prompts too
import sys,glob,math,numpy as np
D='C:/dev/referee/n1227/tester/acc/'
def rd(f):
    r={}
    for k,l in enumerate(open(f)):
        p=l.split()
        if len(p)>1 and ':' in p[1]:
            try: t=int(p[0])
            except ValueError: continue
            r[t]={int(a):float(b) for a,b in(x.split(':') for x in p[1:])}
    return r
def rep(tag,k): 
    if k:
        w=max(k,key=lambda x:x[0]);v=[x[0] for x in k];print('   %-26s %4d pos: mean KL %.5f median %.5f worst %.4f at %d, same first word %.1f%%'%(tag,len(k),np.mean(v),np.median(v),w[0],w[1],100*np.mean([x[2] for x in k])))
def pair(A,B):
    o=[]
    for t in sorted(set(A)&set(B)):
        lo=min(B[t].values());o.append((sum(math.exp(v)*(v-B[t].get(i,lo)) for i,v in A[t].items()),t,max(A[t],key=A[t].get)==max(B[t],key=B[t].get)))
    return o
n=sys.argv[1];ids=open(D+n+'/ids').read().split();O=None
if len(sys.argv)>2:
    f=sys.argv[2]
    if f.endswith('.npy'): O=np.load(f,mmap_mode='r')
    else: a=np.memmap(f,dtype=np.float32,mode='r');O=a.reshape(len(ids),-1) if a.size%len(ids)==0 else a.reshape(int(sys.argv[3]),-1)
print('==',n)
R={}
for f in sorted(glob.glob(D+n+'/*-*.txt')):
    k=f.replace('\\','/').split('/')[-1][:-4];R[k]=rd(f)
if O is not None:
    for k,A in R.items():
        o=[]
        for t in sorted(A):
            if t>=len(O): continue
            x=np.asarray(O[t],dtype=np.float64);x=x-x.max();x-=math.log(np.exp(x).sum())
            o.append((sum(math.exp(x[i])*(x[i]-v) for i,v in A[t].items()),t,int(x.argmax())==max(A[t],key=A[t].get)))
        rep(k+' v exact',o)
for k in R:
    s,q=k.split('-')
    if s!='off' and 'off-'+q in R:
        same=open(D+n+'/%s.txt'%k,'rb').read()==open(D+n+'/off-%s.txt'%q,'rb').read();rep(k+' v off'+(' IDENTICAL' if same else ''),pair(R['off-'+q],R[k]))
for s in sorted({k.split('-')[0] for k in R}):
    if s+'-step' in R and s+'-lens' in R: rep(s+' prompts v own words',pair(R[s+'-step'],R[s+'-lens']))
