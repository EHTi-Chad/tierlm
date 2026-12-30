import json,os,random,subprocess,time,urllib.request
O='C:/dev/referee/zip17';U='http://127.0.0.1:8047';W='river stone lamp garden window copper morning letter bridge winter orange silver market forest'.split()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=150)
os.makedirs(O+'/spill',exist_ok=True); env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; log=open(O+'/spill/log.txt','w')
p=subprocess.Popen([O+'/t/tierlm-server.exe','--web',O+'/t/web','--host','127.0.0.1','--port','8047','--settings',O+'/spill/settings.json','--models','G:/Models','--detailed-log'],cwd=O+'/spill',env=env,stdout=log,stderr=log)
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2); break
        except Exception: time.sleep(.2)
    t=time.time(); post('/api/load',dict(model='nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=True,dflash=True,draft_max=4,lookup=-1,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,vram_limit_mb=8000,threads=12,thinking=False)).read(); print('held to 8,000 MB: loaded in %.0f s'%(time.time()-t),flush=True)
    r=random.Random(5)
    def ask(q,n):
        s='';d={}
        for l in post('/api/chat',dict(messages=[dict(role='user',content=q)],temperature=0,max_tokens=n,workspace=False,commands=False,screenshots=False)):
            if l.startswith(b'data: {'):
                j=json.loads(l[6:]); s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
                if j.get('type')=='error': print('ERROR',str(j)[:300])
        return s,d
    s,d=ask('Write a Python class for a library of books, with comments.',500); print('reply %d tok, %.1f tok/s'%(d['n_gen'],d['gen_tps']),repr(s[:160]),flush=True)
    for c in ('48213','70594'):
        w=[r.choice(W) for _ in range(12000)]; w.insert(r.randrange(2000,10000),'. Remember: the gate code is %s . '%c)
        s,d=ask('Read this list of words. '+' '.join(w)+'\n\nWhat is the gate code hidden in the list? Answer with the number only.',30)
        print('prompt',d.get('n_prompt'),'tok, %.0f tok/s, code %s:'%(d.get('n_prompt',0)/max(d.get('prompt_s',1e-9),1e-9),'RIGHT' if c in s else 'WRONG'),repr(s[:60]),flush=True)
finally: p.terminate(); p.wait(); log.close()
