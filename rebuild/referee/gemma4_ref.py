# Gemma 4 (26B-A4B, E2B, E4B, 31B) worked out in plain full-precision maths (numpy) on the processor, no graphics card: which engine is right?
#   python gemma4_ref.py MODEL.gguf ids.txt N out.npy     the first N tokens; out.npy [N][vocab] log-chances (16-bit)
# Q8IN=1: every product's input rounded to 8 bits a block of 32, as the engine does. KVT=q8_0, q5_0 or q4_0: with that context memory type.
import sys,struct,math,os,time,numpy as np
from concurrent.futures import ThreadPoolExecutor
def index(path):
    f=open(path,'rb'); R=lambda c:struct.unpack('<'+c,f.read(struct.calcsize('<'+c)))[0]; st=lambda:f.read(R('Q')).decode('utf-8','replace')
    sz={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}; K={}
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
half=lambda b:b.copy().view(np.float16).astype(np.float32)
SZ={0:(1,4),1:(1,2),30:(1,2),7:(32,24),8:(32,34),12:(256,144),13:(256,176),14:(256,210)}
def smin(s):                                                 # the K types' 6-bit scales and mins [n][12] -> [n][8] each
    lo,hi=s[:,:4],s[:,4:8]; x=s[:,8:12]
    return np.concatenate([lo&63,(x&15)|((lo>>6)<<4)],1).astype(np.float32),np.concatenate([hi&63,(x>>4)|((hi>>6)<<4)],1).astype(np.float32)
def dec(raw,t,k):
    if t==0: return raw.view(np.float32).reshape(-1,k).copy()
    if t==1: return raw.view(np.float16).reshape(-1,k).astype(np.float32)
    if t==30: return (raw.view(np.uint16).astype(np.uint32)<<16).view(np.float32).reshape(-1,k)
    b=raw.reshape(-1,SZ[t][1]); n=len(b)
    if t==8: return (b[:,2:].view(np.int8)*half(b[:,:2])).reshape(-1,k)
    if t==7:
        h=b[:,4:8].copy().view(np.uint32); q=np.concatenate([b[:,8:]&15,b[:,8:]>>4],1)|((((h>>np.arange(32,dtype=np.uint32))&1)<<4).astype(np.uint8)); return (q*half(b[:,:2])+half(b[:,2:4])).reshape(-1,k)
    if t in (12,13):
        s,m=smin(b[:,4:16]); s=s*half(b[:,:2]); m=m*half(b[:,2:4]); q=b[:,16 if t==12 else 48:].reshape(n,4,32); q=np.stack([q&15,q>>4],2).reshape(n,8,32)
        if t==13: q=q|(((b[:,16:48][:,None]>>np.arange(8,dtype=np.uint8)[None,:,None])&1)<<4)
        return (q*s[...,None]-m[...,None]).reshape(-1,k)
    l=b[:,:128].reshape(n,2,2,32); h=b[:,128:192].reshape(n,2,1,32); q=np.concatenate([l&15,l>>4],2)|(((h>>np.array([0,2,4,6],np.uint8)[None,None,:,None])&3)<<4)
    return ((q.reshape(n,16,16).astype(np.float32)-32)*(b[:,192:208].view(np.int8).astype(np.float32)*half(b[:,208:210]))[...,None]).reshape(-1,k)
mm,base,T,K=index(sys.argv[1]); N=int(sys.argv[3]); ids=np.array(open(sys.argv[2]).read().split(),int)[:N]; Q8=os.environ.get('Q8IN')=='1'; KT=os.environ.get('KVT','')
def get(n,r0=0,rows=None):
    d,t,o=T[n]; k=d[0]; rows=(int(np.prod(d[1:])) if len(d)>1 else 1)-r0 if rows is None else rows; rb=k//SZ[t][0]*SZ[t][1]; a=base+o+r0*rb; return dec(np.asarray(mm[a:a+rows*rb]),t,k)
def rq(x):
    if not Q8: return x
    b=x.reshape(-1,32); d=np.abs(b).max(1,keepdims=True)/127; d[d==0]=1; return (np.round(b/d)*d).reshape(x.shape).astype(np.float32)
def kvq(x):
    if not KT: return x
    b=x.reshape(-1,32); r=np.arange(len(b)); a=np.abs(b)
    if KT=='q8_0': d=a.max(1)/127; q=np.round(b/np.where(d==0,1,d)[:,None])
    else: h=16 if KT=='q5_0' else 8; d=b[r,a.argmax(1)]/-h; q=np.minimum(np.floor(b/np.where(d==0,1,d)[:,None]+h+.5),2*h-1)-h
    return (q*d.astype(np.float16).astype(np.float32)[:,None]).reshape(x.shape).astype(np.float32)
A='gemma4.'; L=K[A+'block_count']; E=K[A+'embedding_length']; H=K[A+'attention.head_count']; W=K[A+'attention.sliding_window']; eps=K[A+'attention.layer_norm_rms_epsilon']; HF,HS=K[A+'attention.key_length'],K[A+'attention.key_length_swa']
BF,BS=K[A+'rope.freq_base'],K[A+'rope.freq_base_swa']; RF,RS=K[A+'rope.dimension_count'],K[A+'rope.dimension_count_swa']; P=K.get(A+'embedding_length_per_layer_input') or 0; NE=K.get(A+'expert_count') or 0; NU=K.get(A+'expert_used_count') or 0; cap=K.get(A+'final_logit_softcapping') or 0
own=L-(K.get(A+'attention.shared_kv_layers') or 0); ff=get('rope_freqs.weight').ravel() if 'rope_freqs.weight' in T else np.ones(RF//2,np.float32); pos=np.arange(N); t0=time.time()
rms=lambda x,w=1.0:x/np.sqrt((x*x).mean(-1,keepdims=True)+eps)*w
gelu=lambda x:.5*x*(1+np.tanh(0.79788456080286536*x*(1+.044715*x*x)))
def rot(x,swa):
    n=RS if swa else RF; i=np.arange(n//2); f=(BS if swa else BF)**(-2.0*i/n)/(1 if swa else ff[:n//2]); th=pos[:,None]*f[None]; c,s=np.cos(th)[:,None].astype(np.float32),np.sin(th)[:,None].astype(np.float32); a,b=x[...,:n//2],x[...,n//2:n]
    return np.concatenate([a*c-b*s,a*s+b*c,x[...,n:]],-1)
x=np.concatenate([get('token_embd.weight',int(t),1) for t in ids])*math.sqrt(E); swas=[T['blk.%d.attn_q.weight'%l][0][1]==H*HS for l in range(L)]; mem={}
if P: pl=(rms((rq(x)@get('per_layer_model_proj.weight').T/math.sqrt(E)).reshape(N,L,P),get('per_layer_proj_norm.weight').ravel())+np.concatenate([get('per_layer_token_embd.weight',int(t),1) for t in ids]).reshape(N,L,P)*math.sqrt(P))/math.sqrt(2)
mlp=lambda h,g:rq(gelu(h@g('ffn_gate.weight').T)*(h@g('ffn_up.weight').T))@g('ffn_down.weight').T
for l in range(L):
    B='blk.%d.'%l; g=lambda s:get(B+s); swa=swas[l]; D=HS if swa else HF
    h=rq(rms(x,g('attn_norm.weight'))); q=rot(rms((h@g('attn_q.weight').T).reshape(N,H,D),g('attn_q_norm.weight').ravel()),swa)
    if l<own:
        G=T[B+'attn_k.weight'][0][1]//D; k=(h@g('attn_k.weight').T).reshape(N,G,D); v=(h@g('attn_v.weight').T).reshape(N,G,D) if B+'attn_v.weight' in T else k
        mem[swa]=(kvq(rot(rms(k,g('attn_k_norm.weight').ravel()),swa)),kvq(rms(v)),G)
    k,v,G=mem[swa]; see=pos[None]<=pos[:,None]
    if swa: see&=pos[None]>pos[:,None]-W
    o=np.zeros((N,H,D),np.float32)
    for a in range(H): s=q[:,a]@k[:,a*G//H].T; s[~see]=-np.inf; s-=s.max(1,keepdims=True); s=np.exp(s); o[:,a]=s/s.sum(1,keepdims=True)@v[:,a*G//H]
    x=x+rms(rq(o.reshape(N,H*D))@g('attn_output.weight').T,g('post_attention_norm.weight')); y=mlp(rq(rms(x,g('ffn_norm.weight'))),g)
    if NE:
        r=rms(x,g('ffn_gate_inp.scale'))/math.sqrt(E); s=r@g('ffn_gate_inp.weight').T; s=np.exp(s-s.max(1,keepdims=True)); s/=s.sum(1,keepdims=True); sel=np.argsort(-s,1,'stable')[:,:NU]; w=np.take_along_axis(s,sel,1); w/=w.sum(1,keepdims=True)
        eq=rq(rms(x,g('pre_ffw_norm_2.weight'))); F=T[B+'ffn_down_exps.weight'][0][0]; sc=g('ffn_down_exps.scale').ravel() if B+'ffn_down_exps.scale' in T else np.ones(NE)
        def one(e):
            i,c=np.nonzero(sel==e)
            if not len(i): return None
            gu=eq[i]@get(B+'ffn_gate_up_exps.weight',e*2*F,2*F).T; return i,c,rq(gelu(gu[:,:F])*gu[:,F:])@get(B+'ffn_down_exps.weight',e*E,E).T*sc[e]
        z=np.zeros((N,NU,E),np.float32)
        with ThreadPoolExecutor(6) as ex:
            for a in ex.map(one,range(NE)):
                if a is not None: z[a[0],a[1]]=a[2]
        y=rms(y,g('post_ffw_norm_1.weight'))+rms((z*w[...,None]).sum(1),g('post_ffw_norm_2.weight'))
    x=x+rms(y,g('post_ffw_norm.weight'))
    if P: x=x+rms(rq(gelu(rq(x)@g('inp_gate.weight').T)*pl[:,l])@g('proj.weight').T,g('post_norm.weight'))
    if B+'layer_output_scale.weight' in T: x=x*g('layer_output_scale.weight').ravel()[0]
    x=x.astype(np.float32)
    if l%10==9: print('layer',l+1,'%.0f s'%(time.time()-t0),flush=True)
z=rq(rms(x,get('output_norm.weight'))); hn='output.weight' if 'output.weight' in T else 'token_embd.weight'; V=T[hn][0][1]; O=np.concatenate([z@get(hn,r,min(16384,V-r)).T for r in range(0,V,16384)],1)
if cap: O=np.tanh(O/cap)*cap
O=O-O.max(1,keepdims=True); O-=np.log(np.exp(O.astype(np.float64)).sum(1,keepdims=True)).astype(np.float32); np.save(sys.argv[4],O.astype(np.float16)); print('done %.0f s'%(time.time()-t0))
nl=[-O[t,ids[t+1]] for t in range(N-1)]; print('perplexity %.3f, right first word %.1f%%'%(math.exp(np.mean(nl)),100*np.mean([O[t].argmax()==ids[t+1] for t in range(N-1)])))
