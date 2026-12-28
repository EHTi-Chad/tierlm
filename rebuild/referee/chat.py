# chat.py EXE MODEL [key=json ...] [--full]: loads a model in the server (128K, 16-bit context memory, no guessing) and asks it a few things: two short questions,
# code, an essay, a second turn. Prints each answer (--full: whole) with its speed, to be read. Set MODELS to the models' folder. Uses the graphics card.
import argparse,json,os,subprocess,time,urllib.error,urllib.request
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8048'
MODELS=os.environ.get('MODELS','C:/tierlm/models'); WORK=os.environ.get('AB_WORK','C:/dev/referee/chat'); os.makedirs(WORK,exist_ok=True)
a=argparse.ArgumentParser(); a.add_argument('exe'); a.add_argument('model'); a.add_argument('kv',nargs='*'); a.add_argument('--full',action='store_true'); o=a.parse_args()
def post(p,b):
    try: return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=3600)
    except urllib.error.HTTPError as e: raise SystemExit('%s: %s'%(p,e.read()[:500]))
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_') or k in os.environ.get('KEEP','').split(',')}; lp=WORK+'/'+os.path.basename(o.model)+'.log'; log=open(lp,'w')
p=subprocess.Popen([o.exe,'--web',REPO+'/web','--host','127.0.0.1','--port','8048','--settings',WORK+'/settings.json','--models',MODELS,'--detailed-log'],cwd=WORK,env=env,stdout=log,stderr=log,creationflags=0x08000000)
def ask(msgs,n):
    s=''; d={}
    for l in post('/api/chat',{'messages':msgs,'temperature':0,'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True}):
        if not l.startswith(b'data: {'): continue
        j=json.loads(l[6:]); s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
        if j.get('type')=='done': d=j
        if j.get('type')=='error': print('ERROR',str(j)[:300])
    print('--- %s\n%s\n   [%s tokens, %s tok/s; prompt %s tokens, %s tok/s]'%(ascii(msgs[-1]['content'][:70]),ascii(s if o.full else s[:700]).replace('\\n','\n'),d.get('n_gen'),round(d.get('gen_tps',0),1),d.get('n_prompt'),round(d.get('n_prompt',0)/max(d.get('prompt_s') or 0,1e-6))),flush=True)
    return s
try:
    for _ in range(200):
        if p.poll() is not None: raise SystemExit('the server stopped: '+lp)
        try: urllib.request.urlopen(U+'/api/info',timeout=2); break
        except Exception: time.sleep(.3)
    b=dict(model=o.model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,threads=8,thinking=False)
    b.update({k:json.loads(v) for k,v in (x.split('=',1) for x in o.kv)}); t0=time.time(); r=post('/api/load',b).read(); print('%s: loaded in %.0f s'%(o.model,time.time()-t0),flush=True)
    u=lambda x:{'role':'user','content':x}
    ask([u('What is 17 times 23? Reply with the number only.')],30); m=[u('Name the capitals of Canada, Japan and Kenya, one a line.')]; s=ask(m,60)
    ask(m+[{'role':'assistant','content':s},u('Now the same three countries with their continents.')],80)
    ask([u('Write a Python function that returns the n-th Fibonacci number, with a short example.')],400); ask([u('Write a short essay about how whales sleep.')],500)
finally: p.terminate(); p.wait(); log.close()
for l in open(lp,encoding='utf-8',errors='replace'):
    if 'engine:' in l or 'VRAM:' in l or 'context:' in l: print('   log: '+l.strip()[:190])
