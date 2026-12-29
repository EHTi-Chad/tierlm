# count.py [KEY=VALUE...] : one load, a greedy and a sampled reply, unload: does the queued guess run, and is it the one asked for? With the engine's own gap times
import subprocess,os,json,time,urllib.request,sys
U='http://127.0.0.1:8047'; W='C:/dev/referee/ab-check'; e={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; e.update(TIERLM_Q4X_DFLASH_CHECK='1'); e.update(x.split('=',1) for x in sys.argv[1:])
log=open(W+'/count.log','w'); p=subprocess.Popen(['C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe','--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8047','--settings',W+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=W,env=e,stdout=log,stderr=log,creationflags=0x08000000)
def post(u,b): return urllib.request.urlopen(urllib.request.Request(U+u,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900).read().decode()
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2); break
        except Exception: time.sleep(.3)
    post('/api/load',dict(model='C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf',device='auto',ctx=131072,kv_type='f16',speculative=True,dflash=True,draft_max=4,lookup=6,split_mode='auto',hot_experts=True,live_experts=True,threads=8,thinking=False))
    for t in (0.0,1.0):
        r=post('/api/chat',{'messages':[{'role':'user','content':'Write a complete Python command line todo app with a JSON file store.'}],'temperature':t,'max_tokens':600,'top_p':.95,'top_k':20,'min_p':.05,'repeat_penalty':1,'workspace':False,'commands':False})
        d=[json.loads(l[6:]) for l in r.splitlines() if l.startswith('data: {')]; d=[x for x in d if x.get('type')=='done'][-1]; print('temperature',t,'%.1f tok/s'%d['gen_tps'],d.get('spec'))
    post('/api/unload',{}); time.sleep(3)
finally: p.terminate(); p.wait(); log.close()
for l in open(W+'/count.log',errors='replace'):
    if any(w in l for w in ('DFlash on the engine:','gaps','idle','error')): print(l.strip()[:420])
