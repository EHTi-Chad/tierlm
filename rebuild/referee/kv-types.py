# scores kv-types.sh's runs and checks the stored bytes against the f32 run's numbers (see kv-types.sh)
import os,math,numpy as np
os.chdir(os.environ.get('W','C:/dev/referee/qwen4-data/kv'))
HD,NKV,POS=256,2,301
def parts(t):
    sz=[int(x) for x in open(t+'/p300.txt')]; b=open(t+'/p300.bin','rb').read(); o=0; P=[]
    for n in sz: P.append(b[o:o+n]); o+=n
    return P
def h2f(a): return np.asarray(a,np.float16)
def enc(t,x):                                   # x [n][32] -> ggml's bytes of each block
    n=len(x); a=np.abs(x); r=np.arange(n)
    if t=='q8_0':
        d=(a.max(1)/np.float32(127)).astype(np.float32); i=np.where(d!=0,np.float32(1)/np.where(d!=0,d,1),0).astype(np.float32)
        v=(x*i[:,None]).astype(np.float32); q=(np.sign(v)*np.floor(np.abs(v)+np.float32(.5))).astype(np.int8)
        return np.concatenate([h2f(d).view(np.uint8).reshape(n,2),q.view(np.uint8)],1)
    five=t=='q5_0'; mx=x[r,a.argmax(1)]; d=(mx/np.float32(-16 if five else -8)).astype(np.float32); i=np.where(d!=0,np.float32(1)/np.where(d!=0,d,1),0).astype(np.float32)
    q=np.minimum((x*i[:,None]+np.float32(16.5 if five else 8.5)).astype(np.float32).astype(np.int32),31 if five else 15)
    lo=((q[:,:16]&15)|((q[:,16:]&15)<<4)).astype(np.uint8); hd=h2f(d).view(np.uint8).reshape(n,2)
    if not five: return np.concatenate([hd,lo],1)
    return np.concatenate([hd,((q>>4&1)<<(np.arange(32)%8)).reshape(n,4,8).sum(2).astype(np.uint8),lo],1)
RB={'f32':1024,'f16':512,'q8_0':272,'q5_0':176,'q4_0':144}
have=[t for t in RB if os.path.exists(t+'/p300.bin')]
def kv3(t):                                     # layer 3's keys and values: the first two parts of 301 rows
    return [p for p in parts(t) if len(p)==POS*NKV*RB[t]][:2]
F=[np.frombuffer(p,np.float32).reshape(-1,32) for p in kv3('f32')]
ids=[int(x) for x in open('ids.txt').read().split()]
def load(f): return [{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f)]
R={t:load(t+'.txt') for t in have}; ref='f16' if 'f16' in R else 'f32'
nl=lambda r,t:-r[t].get(ids[t+1],min(r[t].values())-1)
def kl(b,r): m=min(r.values())-1; return sum(math.exp(lp)*(lp-r.get(i,m)) for i,lp in b.items())
print('type   stored bytes that match     perplexity  same first word as %s  KL to %s'%(ref,ref))
for t in have:
    ok=tot=0
    for f,p in zip(F,kv3(t)):
        w=np.frombuffer(p,np.uint8); e=(f.view(np.uint8) if t=='f32' else h2f(f).view(np.uint8) if t=='f16' else enc(t,f)).reshape(-1); ok+=int((w==e).sum()); tot+=len(e)
    r=R[t]; n=min(len(r),len(ids),len(R[ref]))
    print('%-6s %9d of %9d  %10.3f  %6.1f%%  %.4f'%(t,ok,tot,math.exp(sum(nl(r,i) for i in range(n-1))/(n-1)),100*sum(max(r[i],key=r[i].get)==max(R[ref][i],key=R[ref][i].get) for i in range(n))/n,sum(kl(R[ref][i],r[i]) for i in range(n))/n))
