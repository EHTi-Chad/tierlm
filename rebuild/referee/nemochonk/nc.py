# A test server for NemoChonk of its own (port 8043), never the preview's: settings, chats and learned experts stay in WORK.
#   python nc.py start EXE [ENV=value ...]   python nc.py load [key=json ...]   python nc.py run python,essay 400
#   python nc.py greedy TAG                  python nc.py stop
# The 5080 PC imitated on the 5090 PC: ballast.py 29 (locks 29 GB of RAM), start with TIERLM_TEST_PC_RAM_MB=31700,24000,
# load with vram_limit_mb=15300. Uses the graphics card: ask Chad first.
import sys,json,os,subprocess,time,urllib.request,urllib.error
WORK=os.environ.get('NC_WORK','C:/dev/referee/nemochonk-data/work'); REPO='C:/dev/tierlm-rebuild'; U='http://127.0.0.1:8043'
M='unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf'
P={'human':'please create for me a class in c++ called human. I need it to have 23 properties ot make it unique and I require it to have all the methods for the class. Please comment through out the class for all users to know what it it doing',
'nico':'please create a class in c++ called Nico, with 20 properties and all the methods. you decide what it is',
'castle':'please create for me a HIGHLY detailed, animated voxel scene of a castle with a moat and the surrounding land. Please make it a single HTML / three.js file.',
'python':'Write a complete Python command line todo app with argparse, a JSON file store, due dates, priorities, search and unit tests. Write out all the code in full.',
'essay':'write me a 2000 word essay about whales'}
# long prompts of real text: about 1,800 and 7,000 tokens
_t=open(REPO+'/HANDOFF.md',encoding='utf-8').read()+open(REPO+'/rebuild/LESSONS.md',encoding='utf-8').read()
P['long']='Summarise this in five plain sentences:\n\n'+_t[:7500]; P['longer']='List the ten most important points of this:\n\n'+_t[:28000]
def post(path,b,t=900):
    return urllib.request.urlopen(urllib.request.Request(U+path,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def start(exe,**env):
    os.makedirs(WORK,exist_ok=True)
    e=dict(os.environ,TIERLM_ENGINE='2',TIERLM_Q4X_HC_READ='1',TIERLM_Q4X_EXP2='1',TIERLM_Q4X_ROUTER2='1',TIERLM_Q4X_DENSE2='1',TIERLM_Q4X_Q8S='0',TIERLM_DRAFT_COST='1'); e.update(env)
    log=open(WORK+'/server.log','a')
    p=subprocess.Popen([exe,'--web',REPO+'/web','--host','127.0.0.1','--port','8043','--settings',WORK+'/settings.json','--models','G:/Models'],cwd=WORK,env=e,stdout=log,stderr=log,creationflags=0x08000000)
    open(WORK+'/pid','w').write(str(p.pid))
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2); return
        except Exception: time.sleep(.3)
    raise SystemExit('no server')
def load(**kw):
    b=dict(model=M,device='CUDA0',ctx=131072,kv_type='f16',batch=1024,flash_attn=True,speculative=False,dflash=False,draft_max=0,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,engine=True,engine_v2=True,engine_v2_drafter=True,threads=16,thinking=False,temperature=1,top_k=0,top_p=1,min_p=.005,repeat_penalty=1)
    b.update(kw); t0=time.time()
    try: r=post('/api/load',b).read().decode()
    except urllib.error.HTTPError as e: r='HTTP %d '%e.code+e.read().decode()
    print('load %.0f s'%(time.time()-t0),r[:400])
def run(name,n=400,temp=1,tag=''):
    r=post('/api/chat',{'messages':[{'role':'user','content':P[name]}],'temperature':temp,'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'top_p':.95,'top_k':20,'min_p':.05,'repeat_penalty':1,'presence_penalty':0,'merge_tokens':True})
    last=None; txt=[]
    for l in r:
        if not l.startswith(b'data: '): continue
        try: j=json.loads(l[6:])
        except Exception: continue
        if j.get('type')=='done': last=j
        elif 'texts' in j: txt+=[str(x) for x in j['texts']]
        elif 'text' in j: txt.append(str(j['text']))
        elif 'error' in j or j.get('type')=='error': print('ERROR',str(j)[:300])
    if not last: print(name,'no end'); return
    sp=last.get('spec') or {}; c=sp.get('checks') or last['n_gen']
    print('%-7s %5d tok %6.1f tok/s  %.2f ms a check'%(name,last['n_gen'],last['gen_tps'],1000*last['gen_s']/c)+('  %d of %d guesses kept (%.0f%%), %.2f tok a check'%(sp['accepted'],sp['drafted'],100*sp['accepted']/max(1,sp['drafted']),last['n_gen']/c) if sp else ''),flush=True)
    print('        prompt',{k:v for k,v in last.items() if 'prompt' in k or 'ttft' in k or k.startswith('pp')},flush=True)
    open(WORK+'/last-%s%s.txt'%(name,tag),'w',encoding='utf-8').write(''.join(txt))
c=sys.argv[1] if len(sys.argv)>1 else ''
if c=='start': start(sys.argv[2],**dict(x.split('=',1) for x in sys.argv[3:]))
elif c=='load': load(**{k:json.loads(v) for k,v in (x.split('=',1) for x in sys.argv[2:])})
elif c=='run': [run(x,int(sys.argv[3]) if len(sys.argv)>3 else 400) for x in sys.argv[2].split(',')]
elif c=='greedy': [run(x,200,0,'-'+sys.argv[2]) for x in ('human','python','essay')]
elif c=='stop': subprocess.run(['taskkill','/F','/PID',open(WORK+'/pid').read()],capture_output=True)
else: print(__doc__ or 'see the top of this file')
