# acc.py MODEL N: a text read word by word; every word's likeliest 40 against the first run's. Old: today's attention; new: k_attn_w; 84: with 84 parts.
import math,os,subprocess,sys
M,N=sys.argv[1],int(sys.argv[2]); X='C:/dev/kv-side/build-dev/tierlm-logits.exe'; W='C:/dev/kv-side-out/'; T='C:/dev/tierlm-rebuild/rebuild/referee/prompts/inside-tierlm-3d-50k.txt'
e0=dict(os.environ,TIERLM_CTX='16384',TIERLM_STEP_TOP='40',TIERLM_DFLASH='0',TIERLM_MTP='0')
ids=subprocess.run([X,M,'--step','1'],env=dict(e0,TIERLM_TEXT=T,TIERLM_IDS_ONLY='1'),capture_output=True,text=True).stdout.split()[:N]; open(W+'ids.txt','w').write('\n'.join(ids)); ids=[int(i) for i in ids]
new={'TIERLM_Q4X_ATTN_WIDE':'1'}; n84=dict(new,TIERLM_Q4X_ATT_SPLIT='84'); P=None
for nm,kv,e in [('f16 old','f16',{}),('f16 new','f16',new),('f16 new 84','f16',n84),('f32 old','f32',{}),('q8_0 old','q8_0',{}),('q8_0 new 84','q8_0',n84),('q4_0 new 84','q4_0',n84)]:
    r=subprocess.run([X,M,'--step','@'+W+'ids.txt'],env=dict(e0,**e,TIERLM_KV_TYPE=kv),capture_output=True,text=True)
    Q=[{int(a):float(b) for a,b in (t.split(':') for t in l.split()[1:])} for l in r.stdout.splitlines() if ':' in l]
    if len(Q)<N-1: print(nm,'rows',len(Q),r.stderr[-300:]); continue
    P=P or Q; kl=[max(0,sum(math.exp(v)*(v-q.get(i,min(q.values()))) for i,v in p.items())) for p,q in zip(P,Q)]
    h=len(kl)//2; top=sum(max(p,key=p.get)==max(q,key=q.get) for p,q in zip(P,Q))/len(kl); pp=math.exp(-sum(q.get(ids[i+1],min(q.values())) for i,q in enumerate(Q[:N-1]))/(N-1))
    print('%-12s identical words %5d of %d | drift %.5f (second half %.5f) | same top word %.2f%% | perplexity %.3f'%(nm,sum(p==q for p,q in zip(P,Q)),len(kl),sum(kl)/len(kl),sum(kl[h:])/(len(kl)-h),100*top,pp),flush=True)
