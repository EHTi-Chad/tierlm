# run.py NAME MODEL CTX CHARS KV ARMS [key=json ...]   env ROOT, N (reply tokens), CTX2 (live context change), TEXT
# each arm: its own server; steps: short prompt, long prompt, follow-up (cache reused), live context change + follow-up. Greedy. Texts compared with the first arm.
import json,os,subprocess,sys,time,urllib.request,urllib.error,threading
nm,M,ctx,chars,kv,arms=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),sys.argv[5],sys.argv[6].split(',')
X={a.split('=',1)[0]:json.loads(a.split('=',1)[1]) for a in sys.argv[7:]}; N=int(os.environ.get('N','200')); W='C:/dev/attn-check'; U='http://127.0.0.1:8053'
ARM={'1b':{'TIERLM_Q4X_ATTN_WIDE':'1'},'0':{},'p':{},'pb':{},'0b':{},'1':{'TIERLM_Q4X_ATTN_WIDE':'1'},'2':{'TIERLM_Q4X_ATTN_WIDE':'2'},'170':{'TIERLM_Q4X_ATTN_WIDE':'1','TIERLM_Q4X_ATT_SPLIT':'170'},'o84':{'TIERLM_Q4X_ATT_SPLIT':'84'}}
E0=json.loads(os.environ.get('SET','{}'))
def req(p,b=None,t=600): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
src=open(W+'/text.txt',encoding='utf-8').read()[:chars]
def ask(msgs,n=N):
    t='';d={}
    for l in req('/api/chat',dict(messages=msgs,max_tokens=n,temperature=0,repeat_penalty=1,presence_penalty=0,workspace=False,commands=False,screenshots=False)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]); t+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
            if j.get('type')=='error': t+='ERROR '+str(j); 
    return t,d
base={}
for a in arms:
    lp='%s/log-%s-%s.txt'%(W,nm,a); log=open(lp,'w'); st=W+'/set-%s.json'%nm
    if os.path.exists(st): os.remove(st)
    import shutil; shutil.rmtree(W+'/tierlm-usage',ignore_errors=True)
    s=subprocess.Popen(['C:/dev/attn-check/parent/build-dev/tierlm-server.exe' if a[0]=='p' else 'C:/dev/tierlm-rebuild/build-dev/tierlm-server.exe','--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8053','--settings',st,'--models',os.environ.get('ROOT','C:/dev/models'),'--detailed-log'],cwd=W,env=dict({k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')},**E0,**ARM[a]),stdout=log,stderr=log,creationflags=0x08000000)
    out=[]
    try:
        for _ in range(100):
            if s.poll() is not None: sys.exit('server stopped')
            try: req('/api/info',t=2); break
            except Exception: time.sleep(.2)
        t0=time.time()
        try: req('/api/load',dict(dict(model=M,device='auto',ctx=ctx,kv_type=kv,threads=8,split_mode='auto',settings_v=2,connections=1,speculative=False,dflash=False,lookup=0,thinking=False),**X)).read()
        except urllib.error.HTTPError as e: print(a,'LOAD REFUSED',e.read()[:300]); continue
        vr=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
        def step(k,msgs):
            t,d=ask(msgs); open('%s/txt-%s-%s-%s.txt'%(W,nm,a,k.replace(' ','')),'w',encoding='utf-8').write(t); b=base.setdefault(k,t); same='' if a==arms[0] else 'same' if b==t else 'DIFFERENT at %d of %d'%(next((i for i,(x,y) in enumerate(zip(b,t)) if x!=y),min(len(b),len(t))),len(b))
            sp=d.get('spec') or {}; out.append('%s: %s tok read, %s gen, %.2f ms/tok%s %s'%(k,d.get('n_prompt'),d.get('n_gen'),1000/max(.01,d.get('gen_tps',0) or .01),' drafted %s ok %s'%(sp.get('drafted'),sp.get('accepted')) if sp else '',same)); 
            if 'ERROR' in t: out.append(t[:300])
            return t
        step('short',[dict(role='user',content='Write a Python function that merges two sorted lists, with comments, then the same in C++.')])
        m=[dict(role='user',content=src+'\n\nExplain in detail, in plain prose, how this program works.')]
        t=step('long',m); m+=[dict(role='assistant',content=t),dict(role='user',content='Now quote its first ten lines exactly, then say what each of them does.')]
        t=step('follow',m)
        if os.environ.get('CTX2'):
            try: out.append('ctx change '+json.loads(req('/api/context',dict(ctx=int(os.environ['CTX2']))).read()).__repr__()[:80])
            except urllib.error.HTTPError as e: out.append('ctx change refused '+str(e.read()[:200]))
            m+=[dict(role='assistant',content=t),dict(role='user',content='And the last ten lines?')]; step('after ctx',m)
        vr2=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
        print('%s arm %-3s %.0f s, VRAM %s/%s MB | '%(nm,a,time.time()-t0,vr,vr2)+' | '.join(out),flush=True)
    finally: s.terminate(); s.wait(); log.close()
    k=[l.strip()[:170] for l in open(lp,encoding='utf-8',errors='replace') if 'second kernel' in l or 'CUDA error' in l.lower() or 'illegal' in l]
    for l in dict.fromkeys(k): print('     '+l)
