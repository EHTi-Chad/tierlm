# tune.py EXE MODEL [key=json ...] [TIERLM_X=...]: "Find the fastest settings" as the page's button does it, on a server of its own (port 8047), every line printed;
# then the server is started again and the model loaded with what was saved, to see that the choice holds. Folders and rules: as ab.py. Uses the graphics card.
import json,os,subprocess,sys,time,urllib.request
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8047'
MODELS=os.environ.get('MODELS','C:/tierlm/models'); WORK=os.environ.get('TUNE_WORK','C:/dev/referee/tune'); os.makedirs(WORK,exist_ok=True)
exe,model=sys.argv[1:3]; kv=[x.split('=',1) for x in sys.argv[3:]]
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; env.update({k:v for k,v in kv if k.startswith('TIERLM_')})
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=3600)
def get(p): return json.load(urllib.request.urlopen(U+p,timeout=60))
def start():
    log=open(WORK+'/server.log','a'); p=subprocess.Popen([exe,'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',WORK+'/settings.json','--models',MODELS,'--detailed-log'],cwd=WORK,env=env,stdout=log,stderr=log,creationflags=0x08000000)
    for _ in range(200):
        if p.poll() is not None: raise SystemExit('the server stopped: '+WORK+'/server.log')
        try: get('/api/info'); return p
        except Exception: time.sleep(.3)
b=dict(model=model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=True,dflash=True,draft_max=4,lookup=-1,split_mode='auto',threads=8,thinking=False,temperature=1,top_k=20,top_p=.95,min_p=.05,repeat_penalty=1,settings_v=2)
b.update({k:json.loads(v) for k,v in kv if not k.startswith('TIERLM_')}); p=start(); t0=time.time(); done=None
try:
    for l in post('/api/autotune',b):
        if not l.startswith(b'data: {'): continue
        j=json.loads(l[6:]); s='%4.0f s  '%(time.time()-t0)
        if j['type']=='status': print(s+j['text'],flush=True)
        elif j['type']=='result': print(s+'   %6.1f tok/s  %s'%(j['tps'],j['label']),flush=True)
        elif j['type']=='error': print(s+'ERROR',j['message'])
        else: done=j
    if done: print('saved:',{k:done['settings'].get(k) for k in ('speculative','draft_max','draft_cost','threads','split_mode','live_experts')},done['settings']['tuned'].get('guess_rule'))
finally: p.terminate(); p.wait()
if done:
    p=start()
    try:
        s=json.load(open(WORK+'/settings.json',encoding='utf-8'))['models'][model]; post('/api/load',dict(s,model=model)).read(); i=get('/api/info')
        print('after a new start and a load with the saved settings: guessing %s, %s guesses, guess rule %s'%(i['speculative'],i['draft_max'],i.get('draft_cost')))
    finally: p.terminate(); p.wait()
