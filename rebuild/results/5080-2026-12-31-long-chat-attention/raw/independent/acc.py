# acc.py MODEL N ARM,ARM...: a text read word by word (tierlm-logits); every word's likeliest 40 against the first arm's
import math,os,subprocess,sys
M,N,arms=sys.argv[1],int(sys.argv[2]),sys.argv[3].split(','); X='C:/dev/tierlm-rebuild/build-dev/tierlm-logits.exe'; W='C:/dev/attn-check/'
e0=dict({k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')},TIERLM_CTX='16384',TIERLM_STEP_TOP='40',TIERLM_DFLASH='0',TIERLM_MTP='0',TIERLM_LIVE_MB='8',TIERLM_LIVE_SHARE='1000',TIERLM_LEND_VRAM='0')
A={'old':{},'1':{'TIERLM_Q4X_ATTN_WIDE':'1'},'2':{'TIERLM_Q4X_ATTN_WIDE':'2'},'170':{'TIERLM_Q4X_ATTN_WIDE':'1','TIERLM_Q4X_ATT_SPLIT':'170'}}
ids=subprocess.run([X,M,'--step','1'],env=dict(e0,TIERLM_TEXT=W+'text.txt',TIERLM_IDS_ONLY='1'),capture_output=True,text=True,cwd=W).stdout.split()[:N]; open(W+'ids.txt','w').write('\n'.join(ids)); ids=[int(i) for i in ids]; P=None
for a in arms:
    kv,s=a.split(':'); r=subprocess.run([X,M,'--step','@'+W+'ids.txt'],env=dict(e0,**A[s],TIERLM_KV_TYPE=kv),capture_output=True,text=True,cwd=W)
    Q=[{int(x):float(y) for x,y in (t.split(':') for t in l.split()[1:])} for l in r.stdout.splitlines() if ':' in l]
    if len(Q)<N-1: print(a,'rows',len(Q),r.stderr[-300:]); continue
    P=P or Q; kl=[max(0,sum(math.exp(v)*(v-q.get(i,min(q.values()))) for i,v in p.items())) for p,q in zip(P,Q)]
    top=sum(max(p,key=p.get)==max(q,key=q.get) for p,q in zip(P,Q))/len(kl); pp=math.exp(-sum(q.get(ids[i+1],min(q.values())) for i,q in enumerate(Q[:N-1]))/(N-1))
    print('%-22s %-9s identical %5d of %d | KL %.5f (worst %.3f) | same top word %.2f%% | perplexity %.4f'%(M.split('/')[-1][:22],a,sum(p==q for p,q in zip(P,Q)),len(kl),sum(kl)/len(kl),max(kl),100*top,pp),flush=True)
