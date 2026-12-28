# ess.py NAME...: essays and code, 6 seeds each a start, 0.9.14 against the new build, old new new old; the card held to 8,000 MB, 128K, f16
import sys,os,time,subprocess,json,statistics as st,urllib.request
names=sys.argv[1:]
src=open('C:/dev/tierlm-rebuild/rebuild/referee/every-model.py',encoding='utf-8').read().replace("os.path.abspath(__file__)","'C:/dev/tierlm-rebuild/rebuild/referee/every-model.py'")
src=src[:src.index('for n in sys.argv[3:]')]; sys.argv=['x','C:/dev/referee/n1227/pin/w','x']; exec(src)
E={'old':'C:/dev/referee/n1227/src-0914/build/tierlm-server.exe','new':'C:/dev/referee/n1227/cand/server-pin.exe'}
Q={'essay':'Write a long essay about the history of lighthouses and the people who kept them.','code':'Write a complete C++ class for an inventory system with 15 properties, getters, setters and a small test program.'}
for name in names:
    f,g,live=M[name]; R0={}
    for i,b in enumerate(('old','new','new','old')):
        w='C:/dev/referee/n1227/pin/ess-%s-%s%d'%(name,b,i); os.makedirs(w,exist_ok=True); log=open(w+'/log.txt','w')
        p=subprocess.Popen([E[b],'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models',G,'--detailed-log'],cwd=w,stdout=log,stderr=log,creationflags=0x08000000)
        try:
            for _ in range(150):
                try: urllib.request.urlopen(U+'/api/info',timeout=2);break
                except Exception: time.sleep(.2)
            post('/api/load',dict(model=f,device='auto',ctx=131072,kv_type='f16',batch=0,speculative=True,draft_max=4,dflash=True,lookup=0,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=True,vram_limit_mb=8000,thinking=False)).read()
            for k,q in Q.items():
                ask(q,300,temperature=1,top_k=20,top_p=.95,min_p=.05,seed=99)
                for s in range(6):
                    t,d=ask(q,600,temperature=1,top_k=20,top_p=.95,min_p=.05,seed=s); R0.setdefault((k,b),[]).append(d['gen_tps'])
                    if i==0 and s==0 and k=='essay': print({a:c for a,c in d.items() if isinstance(c,(int,float))},flush=True)
                print(name,k,b,i,[round(x,1) for x in R0[(k,b)][-6:]],flush=True)
        finally: p.terminate(); p.wait(); log.close(); time.sleep(3)
    for k in Q:
        o,n=R0[(k,'old')],R0[(k,'new')]; se=(st.variance(o)/len(o)+st.variance(n)/len(n))**.5
        print('%s %s: old %.1f new %.1f, %+.1f%%, standard error %.1f%%'%(name,k,st.mean(o),st.mean(n),100*(st.mean(n)/st.mean(o)-1),100*se/st.mean(o)),flush=True)
