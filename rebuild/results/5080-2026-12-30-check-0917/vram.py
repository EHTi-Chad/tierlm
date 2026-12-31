# vram.py EXE WORK [vram_limit_mb]: Qwen4 NVFP4, 128K, f16; /api/info's "vram" after the load, a reply and a 12,000-word prompt,
# beside nvidia-smi and Windows' own count for the process (the counter Task Manager's "Dedicated GPU memory" shows).
# Then the server stays up on port 8047 for a look at the page, until a file WORK/stop appears.
import json,os,random,subprocess,sys,time,urllib.request
EXE,WORK=sys.argv[1],sys.argv[2]; LIM=int(sys.argv[3]) if len(sys.argv)>3 else 0
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); U='http://127.0.0.1:8047'; M=1<<20
W='river stone lamp garden window copper morning letter bridge winter orange silver market forest'.split()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800)
os.makedirs(WORK,exist_ok=True); env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; log=open(WORK+'/log.txt','w')
if os.path.exists(WORK+'/stop'): os.remove(WORK+'/stop')
p=subprocess.Popen([EXE,'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',WORK+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=WORK,env=env,stdout=log,stderr=log,creationflags=0x08000000)
def snap(when):
    time.sleep(2)
    j=json.load(urllib.request.urlopen(U+'/api/info',timeout=30)); v=j.get('vram')
    smi=subprocess.run(['nvidia-smi','--query-gpu=memory.total,memory.used,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.strip()
    tm=subprocess.run(['powershell','-NoProfile','-Command',"(Get-Counter '\\GPU Process Memory(pid_%d_*)\\Dedicated Usage').CounterSamples | ForEach-Object { $_.CookedValue } | Measure-Object -Sum | ForEach-Object { $_.Sum }"%p.pid],capture_output=True,text=True).stdout.strip()
    print('\n== %s (n_past %s)'%(when,j.get('n_past'))); print('   vram:',json.dumps(v))
    if v:
        ours=v['weights']+v['lent']+v['kv']+v['work']; other=v['total']-v['free']-ours
        print('   MB: weights %.0f + lent %.0f (%d experts) + kv %.0f (full %.0f) + work %.0f = tierlm %.0f; other %.0f; free %.0f; sum %.0f of total %.0f; known %s'%(
            v['weights']/M,v['lent']/M,v['lent_experts'],v['kv']/M,v['kv_full']/M,v['work']/M,ours/M,other/M,v['free']/M,(ours+max(0,other)+v['free'])/M,v['total']/M,v['known']))
        print('   Windows counter for the process (Task Manager): %s MB; tierlm minus it: %s MB'%(('%.0f'%(float(tm)/M),'%.0f'%((ours-float(tm))/M)) if tm else ('?','?')))
    print('   nvidia-smi MiB total, used, free:',smi); print('   device_free %.0f device_total %.0f MB'%(j.get('device_free',0)/M,j.get('device_total',0)/M),flush=True)
def ask(q,n):
    s='';d={}
    for l in post('/api/chat',dict(messages=[dict(role='user',content=q)],temperature=0,max_tokens=n,workspace=False,commands=False,screenshots=False)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]); s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
            if j.get('type')=='error': print('ERROR',str(j)[:300])
    return s,d
try:
    for _ in range(200):
        try: urllib.request.urlopen(U+'/api/info',timeout=2); break
        except Exception: time.sleep(.3)
    b=dict(model='nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=True,dflash=True,draft_max=4,lookup=-1,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,threads=8,thinking=False)
    if LIM: b['vram_limit_mb']=LIM
    t=time.time(); post('/api/load',b).read(); print('pid %d, vram_limit_mb %s: loaded in %.0f s'%(p.pid,LIM or 'none',time.time()-t),flush=True)
    snap('after the load')
    s,d=ask('Write a Python class for a library of books, with comments.',500); print('reply %d tok, %.1f tok/s'%(d['n_gen'],d['gen_tps']),repr(s[:120])); snap('after a reply of 500 tokens')
    r=random.Random(5); c='48213'; w=[r.choice(W) for _ in range(12000)]; w.insert(r.randrange(2000,10000),'. Remember: the gate code is %s . '%c)
    s,d=ask('Read this list of words. '+' '.join(w)+'\n\nWhat is the gate code hidden in the list? Answer with the number only.',30)
    print('prompt',d.get('n_prompt'),'tok, %.0f tok/s, code %s:'%(d.get('n_prompt',0)/max(d.get('prompt_s',1e-9),1e-9),'RIGHT' if c in s else 'WRONG'),repr(s[:60])); snap('after a prompt of about 12,000 tokens')
    print('\nthe server stays up for the page; make %s/stop to end'%WORK,flush=True)
    while not os.path.exists(WORK+'/stop') and p.poll() is None: time.sleep(1)
    snap('at the end, after the page')
finally: p.terminate(); p.wait(); log.close()
