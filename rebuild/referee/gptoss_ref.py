# gpt-oss-20b worked out in plain full-precision maths (numpy) on the processor, no graphics card: which engine is right?
#   python gptoss_ref.py MODEL.gguf ids.txt N out.npy     the first N tokens; out.npy [N][vocab] log-chances (16-bit)
# Attention with sinks and a 128-token window on every other layer (from the first), YaRN without rounding, the best k experts by score, then
# softmax over just those, clamped SwiGLU with biases. KVT=q4_0 (q5_0, q8_0): with that context memory type. Q8IN=1: every product's input rounded to 8 bits a block of 32, as the engine does.
import sys,struct,math,os,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
def index(path):
    f=open(path,'rb'); R=lambda c:struct.unpack('<'+c,f.read(struct.calcsize('<'+c)))[0]; st=lambda:f.read(R('Q')).decode('utf-8','replace')
    sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; K={}; al=32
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
    for _ in range(nk): k=st();K[k]=val(R('I'))
    T={}
    for _ in range(nt): n=st();d=[R('Q') for _ in range(R('I'))];t=R('I');T[n]=(d,t,R('Q'))
    al=K.get('general.alignment') or 32
    return np.memmap(path,np.uint8,'r'),(f.tell()+al-1)//al*al,T,K
KV=np.array([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12],np.float32)
RB={0:lambda k:4*k,8:lambda k:k//32*34,39:lambda k:k//32*17}
mm,base,T,K=index(sys.argv[1]); N=int(sys.argv[3]); ids=np.array(open(sys.argv[2]).read().split(),int)[:N]; Q8=os.environ.get('Q8IN')=='1'
def get(n,r0=0,rows=None):
    d,t,o=T[n]; k=d[0]; rows=(int(np.prod(d[1:])) if len(d)>1 else 1)-r0 if rows is None else rows; rb=RB[t](k); a=base+o+r0*rb; raw=np.asarray(mm[a:a+rows*rb])
    if t==0: return raw.view(np.float32).reshape(-1,k).copy()
    if t==8: b=raw.reshape(-1,34); return (b[:,2:].view(np.int8)*b[:,:2].copy().view(np.float16).astype(np.float32)).reshape(-1,k)
    b=raw.reshape(-1,17); q=b[:,1:]; return (np.concatenate([KV[q&15],KV[q>>4]],1)*np.exp2(b[:,0].astype(np.float32)-128)[:,None]).reshape(-1,k)
def rq(x):
    if not Q8: return x
    b=x.reshape(-1,32); d=np.abs(b).max(1,keepdims=True)/127; d[d==0]=1; return (np.round(b/d)*d).reshape(x.shape).astype(np.float32)
KT=os.environ.get('KVT','')
def kvq(x):                                                # KVT=q8_0, q5_0 or q4_0: the keys and values through that context memory type
    if not KT: return x
    b=x.reshape(-1,32); r=np.arange(len(b)); a=np.abs(b)
    if KT=='q8_0': d=a.max(1)/127; q=np.round(b/np.where(d==0,1,d)[:,None])
    else:
        h=16 if KT=='q5_0' else 8; d=b[r,a.argmax(1)]/-h; q=np.minimum(np.floor(b/np.where(d==0,1,d)[:,None]+h+.5),2*h-1)-h
    return (q*d.astype(np.float16).astype(np.float32)[:,None]).reshape(x.shape).astype(np.float32)
A='gpt-oss.'; L=K[A+'block_count']; E=K[A+'embedding_length']; H=K[A+'attention.head_count']; G=K[A+'attention.head_count_kv']; D=K[A+'attention.key_length']; W=K[A+'attention.sliding_window']
F=K[A+'expert_feed_forward_length']; NE=K[A+'expert_count']; NU=K[A+'expert_used_count']; eps=K[A+'attention.layer_norm_rms_epsilon']; bs=K[A+'rope.freq_base']; fac=K[A+'rope.scaling.factor']; org=K[A+'rope.scaling.original_context_length']
i=np.arange(D//2); inv=bs**(-2.0*i/D); lo,hi=(D*math.log(org/(b*2*math.pi))/(2*math.log(bs)) for b in (32.0,1.0)); lo=max(lo,0); hi=min(hi,D-1)
ramp=1-np.clip((i-lo)/(hi-lo if hi!=lo else .001),0,1); inv=inv*((1-ramp)/fac+ramp); ms=0.1*math.log(fac)+1
th=np.arange(N)[:,None]*inv[None]; cs,sn=(np.cos(th)*ms).astype(np.float32),(np.sin(th)*ms).astype(np.float32)
def rot(x): a,b=x[...,:D//2],x[...,D//2:]; c,s=cs[:,None],sn[:,None]; return np.concatenate([a*c-b*s,a*s+b*c],-1)
rms=lambda x,w:x/np.sqrt((x*x).mean(1,keepdims=True)+eps)*w
x=np.concatenate([get('token_embd.weight',int(t),1) for t in ids]); t0=time.time(); pos=np.arange(N)
for l in range(L):
    P='blk.%d.'%l; g=lambda s:get(P+s)
    h=rq(rms(x,g('attn_norm.weight')))
    q=rot((h@g('attn_q.weight').T+g('attn_q.bias')).reshape(N,H,D)); k=rot((h@g('attn_k.weight').T+g('attn_k.bias')).reshape(N,G,D)); v=(h@g('attn_v.weight').T+g('attn_v.bias')).reshape(N,G,D)
    k,v=kvq(k),kvq(v)
    see=pos[None]<=pos[:,None]
    if l%2==0: see&=pos[None]>pos[:,None]-W
    sk=g('attn_sinks.weight').ravel(); o=np.zeros((N,H,D),np.float32)
    for a in range(H):
        s=q[:,a]@k[:,a*G//H].T/math.sqrt(D); s[~see]=-np.inf; s=np.concatenate([s,np.full((N,1),sk[a],np.float32)],1); s-=s.max(1,keepdims=True); s=np.exp(s); s/=s.sum(1,keepdims=True); o[:,a]=s[:,:N]@v[:,a*G//H]
    x=x+rq(o.reshape(N,H*D))@g('attn_output.weight').T+g('attn_output.bias')
    f=rms(x,g('post_attention_norm.weight')); fq=rq(f); sc=f@g('ffn_gate_inp.weight').T+g('ffn_gate_inp.bias'); sel=np.argsort(-sc,1,'stable')[:,:NU]; w=np.take_along_axis(sc,sel,1); w=np.exp(w-w.max(1,keepdims=True)); w/=w.sum(1,keepdims=True)
    bg,bu,bd=g('ffn_gate_exps.bias'),g('ffn_up_exps.bias'),g('ffn_down_exps.bias')
    def one(e):
        r,c=np.nonzero(sel==e)
        if not len(r): return None
        u=np.clip(fq[r]@get(P+'ffn_up_exps.weight',e*F,F).T+bu[e],-7,7); y=np.minimum(fq[r]@get(P+'ffn_gate_exps.weight',e*F,F).T+bg[e],7); y=y/(1+np.exp(-1.702*y))*(u+1)
        return r,c,rq(y)@get(P+'ffn_down_exps.weight',e*E,E).T+bd[e]
    y=np.zeros((N,NU,E),np.float32)
    with ThreadPoolExecutor(6) as ex:
        for z in ex.map(one,range(NE)):
            if z is not None: y[z[0],z[1]]=z[2]
    x=x+(y*w[...,None]).sum(1)
    if l%6==5: print('layer',l+1,'%.0f s'%(time.time()-t0),flush=True)
z=rq(rms(x,get('output_norm.weight'))); V=T['output.weight'][0][1]; O=np.concatenate([z@get('output.weight',r,min(16384,V-r)).T for r in range(0,V,16384)],1)
O-=O.max(1,keepdims=True); O-=np.log(np.exp(O.astype(np.float64)).sum(1,keepdims=True)).astype(np.float32); np.save(sys.argv[4],O.astype(np.float16)); print('done %.0f s'%(time.time()-t0))
