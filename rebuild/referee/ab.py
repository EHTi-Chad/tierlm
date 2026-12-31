# ab.py: one program, one model, several sets of switches in turns; every run's speed listed, every reply saved to be read.
#   python ab.py EXE MODEL [key=json ...] --set none --set old=TIERLM_X=0,TIERLM_Y=0 [--turns 2] [--prompts python,human,essay] [--n 600] [--temp 1]
#   MODEL: its id under MODELS. key=json: settings of /api/load (128K, 16-bit context memory unless given).
#   Folders (environment): MODELS (default C:/tierlm/models: only read), AB_WORK (default C:/dev/referee/ab: settings, learned experts, logs, replies).
# A server of its own on port 8047, never the user's. Uses the graphics card: one test at a time.
# --hold: the VRAM experts stay in place (TIERLM_LIVE_PER_LAYER=0, TIERLM_LEND_VRAM=0) and every start gets the same learned experts (a copy put back),
#   so greedy texts can be compared word for word. Set vram_limit_mb too: free VRAM moves from start to start, and an expert on the processor rounds differently.
# A set may name another program: --set test4=EXE=C:/path/tierlm-server.exe[,TIERLM_X=0] (two builds in turns, from the same learned experts).
# A value with a comma in it: ; between the switches instead (--set "a=TIERLM_TEST_PC_RAM_MB=16000,12000;TIERLM_X=1").
# --seed: every start gets the same learned experts, and they move as usual (for timing the moves).
# --spec '{"draft_max":4,"draft_p_min":0.5}': sent to /api/spec after each load (a guess floor: the load call doesn't take it).
# --same: with --temp 0, says whether each prompt's text is the same in every set.
import argparse,json,os,shutil,subprocess,sys,time,urllib.error,urllib.request
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8047'
MODELS=os.environ.get('MODELS','C:/tierlm/models'); WORK=os.environ.get('AB_WORK','C:/dev/referee/ab')
P={'human':'please create for me a class in c++ called human. I need it to have 23 properties ot make it unique and I require it to have all the methods for the class. Please comment through out the class for all users to know what it it doing',
'nico':'please create a class in c++ called Nico, with 20 properties and all the methods. you decide what it is',
'castle':'please create for me a HIGHLY detailed, animated voxel scene of a castle with a moat and the surrounding land. Please make it a single HTML / three.js file.',
'python':'Write a complete Python command line todo app with argparse, a JSON file store, due dates, priorities, search and unit tests. Write out all the code in full.',
'essay':'write me a 2000 word essay about whales',
'sum':'What is 17 + 25? Then write two short sentences about the sea.'}
P['long']='Summarise this in five plain sentences:\n\n'+open(REPO+'/README.md',encoding='utf-8').read()[:7500]
P['longer']='Summarise this in ten plain sentences:\n\n'+open(REPO+'/docs/ARCHITECTURE.md',encoding='utf-8').read()[:45000]      # (about 11,000 tokens: several pieces)
a=argparse.ArgumentParser(); a.add_argument('exe'); a.add_argument('model'); a.add_argument('kv',nargs='*'); a.add_argument('--set',action='append',default=[],dest='sets')
a.add_argument('--turns',type=int,default=1); a.add_argument('--prompts',default='python,human,essay'); a.add_argument('--n',type=int,default=600); a.add_argument('--temp',type=float,default=1.0)
a.add_argument('--hold',action='store_true'); a.add_argument('--seed',action='store_true'); a.add_argument('--same',action='store_true'); a.add_argument('--tag',default=''); a.add_argument('--spec',default=''); o=a.parse_args()
def post(path,b,t=1800): return urllib.request.urlopen(urllib.request.Request(U+path,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
os.makedirs(WORK,exist_ok=True); texts={}; speeds={}
USE,KEPT=WORK+'/tierlm-usage',WORK+'/tierlm-usage-start'
if (o.hold or o.seed) and os.path.isdir(USE): shutil.rmtree(KEPT,ignore_errors=True); shutil.copytree(USE,KEPT)
def one(name,env,turn):
    e={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; e.update(env)       # (only the switches named)
    if o.hold: e.update(TIERLM_LIVE_PER_LAYER='0',TIERLM_LEND_VRAM='0')
    if (o.hold or o.seed) and os.path.isdir(KEPT): shutil.rmtree(USE,ignore_errors=True); shutil.copytree(KEPT,USE)
    lp='%s/%s%s-%d.log'%(WORK,o.tag,name,turn); log=open(lp,'w')
    p=subprocess.Popen([env.get('EXE',o.exe),'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',WORK+'/settings.json','--models',MODELS,'--detailed-log'],cwd=WORK,env=e,stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(200):
            if p.poll() is not None: raise SystemExit('the server stopped: '+lp)
            try: urllib.request.urlopen(U+'/api/info',timeout=2); break
            except Exception: time.sleep(.3)
        b=dict(model=o.model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=True,dflash=True,draft_max=4,lookup=-1,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,threads=8,thinking=False)
        b.update({k:json.loads(v) for k,v in (x.split('=',1) for x in o.kv)}); t0=time.time()
        try: post('/api/load',b).read()
        except urllib.error.HTTPError as x: print(name,'LOAD FAILED',x.read().decode()[:400]); return
        if o.spec: post('/api/spec',json.loads(o.spec)).read()
        print('%s, turn %d: loaded in %.0f s'%(name,turn,time.time()-t0),flush=True)
        for q in o.prompts.split(','):
            last=None; txt=''
            for l in post('/api/chat',{'messages':[{'role':'user','content':P[q]}],'temperature':o.temp,'max_tokens':o.n,'workspace':False,'commands':False,'screenshots':False,'top_p':.95,'top_k':20,'min_p':.05,'repeat_penalty':1,'presence_penalty':0,'merge_tokens':True}):
                if not l.startswith(b'data: {'): continue
                j=json.loads(l[6:]); txt+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
                if j.get('type')=='done': last=j
                if j.get('type')=='error': print('   ERROR',str(j)[:300])
            open('%s/%s%s-%d-%s.txt'%(WORK,o.tag,name,turn,q),'w',encoding='utf-8').write(txt)
            if not last: print('   %-7s no end'%q); continue
            sp=last.get('spec') or {}; c=sp.get('checks') or last['n_gen']; texts.setdefault(q,{})[(name,turn)]=txt; speeds.setdefault((name,q),[]).append(last['gen_tps'])
            print('   %-7s %5d tok %6.1f tok/s, %.2f ms a check, %.2f words a check'%(q,last['n_gen'],last['gen_tps'],1000*last['gen_s']/c,last['n_gen']/c),flush=True)
    finally:
        p.terminate(); p.wait(); log.close()
    for l in open(lp,encoding='utf-8',errors='replace'):
        if any(w in l for w in ('engine:','experts: ','RAM pool:','VRAM lent')) and turn==1: print('      '+l.strip()[:230])
S=[(x.split('=',1)[0],dict(y.split('=',1) for y in x.split('=',1)[1].split(';' if ';' in x else ','))) if '=' in x else (x,{}) for x in (o.sets or ['none'])]
for t in range(1,o.turns+1):
    for name,env in (S if t%2 else S[::-1]): one(name,env,t)                                    # (in turns, the order swapped each time)
print('\naverages, every run in brackets'); 
for (name,q),v in sorted(speeds.items(),key=lambda x:(x[0][1],x[0][0])): print('  %-7s %-10s %6.1f  (%s)'%(q,name,sum(v)/len(v),' '.join('%.1f'%x for x in v)))
if o.same:
    for q,d in texts.items():
        r=list(d.items()); n=[next((i for i,(x,y) in enumerate(zip(r[0][1],t)) if x!=y),min(len(r[0][1]),len(t))) if t!=r[0][1] else -1 for _,t in r]
        print('  %-7s %s'%(q,'the same text in all %d runs'%len(r) if all(x<0 for x in n) else 'DIFFERS from the first run, from character: '+', '.join('%s-%d: %s'%(k[0],k[1],'same' if x<0 else x) for (k,_),x in zip(r,n))))
