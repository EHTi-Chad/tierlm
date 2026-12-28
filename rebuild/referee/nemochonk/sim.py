# Which experts to keep in RAM and VRAM, tried on recorded picks (4,500 reply words; TIERLM_ENGINE_ROUTE_DUMP=file records them)
DATA='C:/dev/referee/nemochonk-data/'
import numpy as np,struct,heapq,sys
from collections import OrderedDict
b=open(DATA+'picks.bin','rb').read(); T=[]; o=0
while o<len(b):
    n=struct.unpack_from('<i',b,o)[0]; o+=4; a=np.frombuffer(b,np.int16,n*400,o).reshape(n,40,10); o+=n*800; T+=list(a)
T=np.array(T); print('tokens',len(T))
L=[l for l in range(40) if (T[:,l]>=0).all()]; print('expert layers',len(L)); X=(T[:,L].astype(int)+np.arange(len(L))[None,:,None]*512).reshape(len(T),-1)   # [token][280]
u=np.frombuffer(open(DATA+'usage-learned/6a998b3cd8431f68.bin','rb').read()[-20480*4:],np.float32).reshape(40,512)[L].reshape(-1); N=len(u)
print('distinct in 900:',[len(np.unique(X[i:i+900])) for i in range(0,4500,900)],' in 100:',len(np.unique(X[1000:1100])))
def rep(name,v,r,s,mv=0,part=None):
    n=len(X); c=6+r/n*.04+s/n*.6+mv/n*.12; print('%-44s vram %.0f%% ram %5.1f ssd %5.1f a token, moves %4.1f -> %.1f ms = %.0f tok/s'%(name,100*v/n/280,r/n,s/n,mv/n,c,1000/c),flush=True)
def sim(name,V,R,vram='static',ram='lru',learned=True,fade=.97,margin=1.5,k=8):
    use=u if learned else np.random.default_rng(1).random(N)*1e-3
    order=np.argsort(-use); inV=np.zeros(N,bool); inV[order[:V]]=1
    lru=OrderedDict((int(e),0) for e in order[V:V+R][::-1]); inR=np.zeros(N,bool); inR[list(lru)]=1
    sc=use/use.max()*3 if learned else use*1.; ls=use/use.mean()*8 if learned else use*1.
    v=r=s=mv=0
    for t,x in enumerate(X):
        q=x[~inV[x]]; v+=280-len(q); hit=inR[q]; r+=int(len(q)); s+=int((~hit).sum())
        if ram=='lru':
            for e in q:
                e=int(e)
                if e in lru: lru.move_to_end(e)
                else: lru[e]=0; inR[e]=1
            while len(lru)>R: inR[lru.popitem(last=False)[0]]=0
        elif ram=='lfu':
            ls[q]+=1
            if t%16==15:
                w=np.where(inV,-1,ls*np.where(inR,1.3,1)+np.where(inR,.25,0)); top=np.argpartition(-w,R)[:R]; inR[:]=0; inR[top]=1; ls*=.85
        sc*=fade; sc[x]+=1
        if vram=='live':
            c=q[np.argsort(-sc[q])][:k]; vv=np.flatnonzero(inV); vv=vv[np.argpartition(sc[vv],k)[:k]]; vv=vv[np.argsort(sc[vv])]
            for a,b in zip(c,vv):
                if sc[a]>sc[b]*margin+.5:
                    inV[a]=1; inV[b]=0; mv+=1
                    if ram=='lru':
                        lru.pop(int(a),None); inR[a]=0; lru[int(b)]=0; inR[b]=1   # (the outgoing one goes to RAM: written back)
    rep(name,v,r,s,mv)
def old(V,P):
    layer=u.reshape(-1,512).sum(1); pin=np.argsort(-layer)[:12]; ispin=np.zeros(N//512,bool); ispin[pin]=1
    inV=np.zeros(N,bool); inV[np.argsort(-u)[:V]]=1; lru=OrderedDict(); v=r=s=0
    for x in X:
        q=x[~inV[x]]; v+=280-len(q); r+=len(q)
        for e in q:
            e=int(e)
            if ispin[e//512]: continue
            if e in lru: lru.move_to_end(e)
            else: s+=1; lru[e]=0
        while len(lru)>P: lru.popitem(last=False)
    rep('old layout: 12 layers pinned, rest LRU %d'%P,v,r,s)
V=2600
old(V,1400); old(V,600)
sim('keep set as built (LFU 5100), VRAM static',V,5100,ram='lfu')
sim('RAM LRU 6500, VRAM static',V,6500)
sim('RAM LRU 6000, VRAM static',V,6000)
sim('RAM LRU 6500 + VRAM follows, written back',V,6500,vram='live')
sim('RAM LRU 6500 + VRAM follows, slow',V,6500,vram='live',margin=3,k=2)
sim('unlearned: RAM LRU 6500, VRAM static',V,6500,learned=False)
sim('unlearned: RAM LRU 6500 + VRAM follows',V,6500,vram='live',learned=False)
