# NemoChonk's MTP block worked out in plain full-precision maths on the processor (about 25 s, no graphics card), to check the engine's.
# In a folder with ids3k.txt (token ids) and hid.bin (the block's input), both from the same tierlm-logits run:
#   TIERLM_STEP_TOP=40 TIERLM_SAVE_HIDDEN=hid.bin tierlm-logits MODEL --mtp-step @ids3k.txt > new.txt
#   python mtp_ref.py new.txt [others.txt ...]
# Compare only runs with the same input (TIERLM_LOAD_HIDDEN=hid.bin): the main model's output moves a little between runs and text
# lengths, and this block magnifies it (mean KL 0.06 between two correct runs). TIERLM_MTP_FILL=N: the first N tokens as a prompt.
import numpy as np,struct,mmap,math,time,sys,os
def rd(f): return [{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f)]
def cmp(o,w,nm):
    n=min(len(o),len(w)); k=np.array([sum(math.exp(lp)*(lp-w[t].get(i,min(w[t].values())-1)) for i,lp in o[t].items()) for t in range(n)])
    s=np.array([max(o[t],key=o[t].get)==max(w[t],key=w[t].get) for t in range(n)])
    print('%-34s mean KL %.4f median %.5f | first 2,048: %.4f after: %.4f | same first word %.1f%%'%(nm,k.mean(),np.median(k),k[:2048].mean(),k[2048:].mean(),100*s.mean()),flush=True)
D='G:/Models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/'
def index(path):
    f=open(path,'rb'); R=lambda c:struct.unpack('<'+c,f.read(struct.calcsize('<'+c)))[0]; st=lambda:f.read(R('Q')).decode('utf-8','replace')
    sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    al=32
    def val(t):
        if t==8: return st()
        if t==9:
            a=R('I');n=R('Q')
            if a==8:
                for _ in range(n): f.seek(R('Q'),1)
            else: f.seek(n*sz[a],1)
            return None
        return R({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
    f.read(4);R('I');nt=R('Q');nk=R('Q')
    for _ in range(nk):
        k=st();v=val(R('I'))
        if k=='general.alignment': al=v
    T={}
    for _ in range(nt):
        n=st();d=[R('Q') for _ in range(R('I'))];t=R('I');o=R('Q');T[n]=(d,t,o)
    base=(f.tell()+al-1)//al*al
    mm=np.memmap(path,np.uint8,'r'); return mm,base,T
KV=np.array([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12],np.float32)
def dec(raw,t,k):
    if t==0: return raw.view(np.float32).reshape(-1,k).copy()
    if t==1: return raw.view(np.float16).reshape(-1,k).astype(np.float32)
    if t==30: return (raw.view(np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(-1,k)
    if t==8:
        b=raw.reshape(-1,34); d=b[:,:2].copy().view(np.float16).astype(np.float32); return (b[:,2:].view(np.int8)*d).reshape(-1,k)
    if t==39:
        b=raw.reshape(-1,17); d=np.exp2(b[:,0].astype(np.float32)-128)[:,None]; q=b[:,1:]
        return (np.concatenate([KV[q&15],KV[q>>4]],1)*d).reshape(-1,k)
    raise SystemExit('type %d'%t)
RB={0:lambda k:4*k,1:lambda k:2*k,30:lambda k:2*k,8:lambda k:k//32*34,39:lambda k:k//32*17}
class G:
    def __init__(s,p): s.mm,s.base,s.T=index(p)
    def get(s,n,r0=0,rows=None):
        d,t,o=s.T[n]; k=d[0]; tot=int(np.prod(d[1:])) if len(d)>1 else 1; rows=tot-r0 if rows is None else rows; rb=RB[t](k)
        a=s.base+o+r0*rb; return dec(np.asarray(s.mm[a:a+rows*rb]),t,k)
t0=time.time()
m=G(D+'mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf')
mains=[G(D+f) for f in sorted(os.listdir(D)) if 'UD-Q8_K_XL' in f and f.endswith('.gguf')]
def M(n):
    for g in mains:
        if n in g.T: return g
ids=np.array(open('ids3k.txt').read().split(),int); n=len(ids); E=3072
Q8IN=os.environ.get('Q8IN')=='1'
def rq(x):
    if not Q8IN: return x
    b=x.reshape(-1,32); d=np.abs(b).max(1,keepdims=True)/127; d[d==0]=1; return (np.round(b/d)*d).reshape(x.shape).astype(np.float32)
W=lambda s:m.get('blk.40.'+s)
rms=lambda x,w,eps=1e-5:x/np.sqrt((x*x).mean(1,keepdims=True)+eps)*w
ln=lambda x,w,b:(x-x.mean(1,keepdims=True))/np.sqrt(x.var(1,keepdims=True)+1e-6)*w+b
g=M('token_embd.weight'); print('embedding type',g.T['token_embd.weight'][1],'head type',M('output.weight').T['output.weight'][1])
e=np.concatenate([g.get('token_embd.weight',int(i),1) for i in ids]); h=np.fromfile('hid.bin',np.float32).reshape(-1,E)
x=np.concatenate([rq(rms(e,W('nextn.enorm.weight'))),rq(rms(h,W('nextn.hnorm.weight')))],1)@W('nextn.eh_proj.weight').T
a=rms(x,W('attn_norm.weight')); aq=rq(a); s=rms(x,W('ffn_pre_exp_norm.weight')); sq=rq(s)
q=aq@W('attn_q.weight').T; k=aq@W('attn_k.weight').T; v=aq@W('attn_v.weight').T
ik=ln(aq@W('indexer.attn_k.weight').T,W('indexer.k_norm.weight'),W('indexer.k_norm.bias'))
iq=rq(ln(a,W('indexer.q_norm.weight'),W('indexer.q_norm.bias')))@W('indexer.attn_q_b.weight').T
iw=aq@W('indexer.proj.weight').T/math.sqrt(128*4)
f16=lambda t:t.astype(np.float16).astype(np.float32); k,v,ik=map(f16,(k,v,ik))
o=np.zeros((n,4096),np.float32)
for t in range(n):
    kk,vv=k[:t+1],v[:t+1]
    if t+1>2048:
        sc=(np.maximum(ik[:t+1]@iq[t].reshape(4,128).T,0)*iw[t]).sum(1); p=np.argpartition(-sc,2047)[:2048]; kk,vv=kk[p],vv[p]
    l=q[t].reshape(16,256)@kk.T/16; l-=l.max(1,keepdims=True); l=np.exp(l); l/=l.sum(1,keepdims=True); o[t]=(l@vv).ravel()
y=x+rq(o)@W('attn_output.weight').T
relu2=lambda z:np.maximum(16*np.tanh(z/16),0)**2
pr=1/(1+np.exp(-(sq if Q8IN and os.environ.get('RQ')=='1' else s)@W('ffn_gate_inp.weight').T)); sel=np.argsort(-(pr+W('exp_probs_b.bias')),1,'stable')[:,:10]
w=np.take_along_axis(pr,sel,1); w=w/w.sum(1,keepdims=True)*3.16
la=rq(sq@W('ffn_latent_down.weight').T); moe=np.zeros((n,768),np.float32)
for ex in range(512):
    r,c=np.nonzero(sel==ex)
    if not len(r): continue
    U=m.get('blk.40.ffn_up_exps.weight',ex*4096,4096); Dn=m.get('blk.40.ffn_down_exps.weight',ex*768,768)
    np.add.at(moe,r,rq(relu2(la[r]@U.T))@Dn.T*w[r,c][:,None])
f=rq(rms(y,W('ffn_norm.weight')))
y2=y+rq(rms(moe,W('ffn_routed_norm.weight')))@W('ffn_latent_up.weight').T+rq(relu2(f@W('ffn_up_shexp.weight').T))@W('ffn_down_shexp.weight').T
z=rq(rms(y2,W('nextn.shared_head_norm.weight')))
gh=M('output.weight'); L=np.concatenate([z@gh.get('output.weight',r,16384).T for r in range(0,262144,16384)],1)
out=[]
for t in range(n):
    l=L[t].astype(np.float64); l-=l.max(); l-=math.log(np.exp(l).sum()); p=np.argpartition(-l,40)[:40]; out.append({int(i):float(l[i]) for i in p})
nm='full precision' if not Q8IN else '8-bit inputs'
print('%s: %.0f s, expert picks'%(nm,time.time()-t0),sel[5].tolist())
nll=[-out[t].get(int(ids[t+1]),min(out[t].values())-1) for t in range(n-1)]; print('  perplexity %.3f'%math.exp(np.mean(nll)))
for f_ in sys.argv[1:]: cmp(out,rd(f_),nm+' vs '+f_)
