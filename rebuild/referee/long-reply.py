# long-reply.py EXE MODEL SEED [key=json ...] --set new= --set old=TIERLM_POOL_PREFILL=0 [--size 8000] [--tokens 800] [--turns 2]
# How fast a long reply is after a long prompt, by each set of switches in turns (new old, then old new). Every start gets a fresh copy of SEED (settings, learned
# experts, VRAM note). A short chat first, as warm-up. Replies are saved beside the logs, to be read. Server and rules: as prompts.py. Uses the graphics card.
import argparse,json,os,random,shutil,subprocess,time,urllib.request
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8047'
a=argparse.ArgumentParser(); a.add_argument('exe'); a.add_argument('model'); a.add_argument('seed'); a.add_argument('kv',nargs='*'); a.add_argument('--set',action='append',default=[],dest='sets')
a.add_argument('--size',type=int,default=8000); a.add_argument('--tokens',type=int,default=800); a.add_argument('--turns',type=int,default=2); a.add_argument('--out',default='C:/dev/referee/long-reply'); o=a.parse_intermixed_args()
W='river stone lamp garden window copper morning letter bridge winter orange silver market forest candle harbour engine pencil mirror valley'.split()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=3600)
def chat(q,n):
    d=None; s=''
    for l in post('/api/chat',{'messages':[{'role':'user','content':q}],'temperature':0,'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True}):
        if not l.startswith(b'data: {'): continue
        j=json.loads(l[6:]); s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
        if j.get('type')=='done': d=j
        if j.get('type')=='error': print('   ERROR',str(j)[:300])
    return s,d or {}
S=[(x.partition('=')[0],dict(y.split('=',1) for y in x.partition('=')[2].split(',') if y)) for x in o.sets]
for t in range(o.turns):
    for name,sw in (S if t%2==0 else S[::-1]):
        w='%s/%s-%d'%(o.out,name,t+1); shutil.rmtree(w,ignore_errors=True); shutil.copytree(o.seed,w)
        env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; env.update(sw); log=open(w+'/server.log','w')
        p=subprocess.Popen([o.exe,'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',w+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=w,env=env,stdout=log,stderr=log,creationflags=0x08000000)
        try:
            for _ in range(200):
                if p.poll() is not None: raise SystemExit('the server stopped: '+w)
                try: urllib.request.urlopen(U+'/api/info',timeout=2); break
                except Exception: time.sleep(.3)
            b=dict(model=o.model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,threads=8,thinking=False)
            b.update({k:json.loads(v) for k,v in (x.split('=',1) for x in o.kv)}); t0=time.time(); post('/api/load',b).read(); print('%s, turn %d: loaded in %.0f s'%(name,t+1,time.time()-t0),flush=True)
            r=random.Random(7); chat('Write a short poem about a lamp.',100)
            text='\n'.join('Line %d: '%i+' '.join(r.choice(W) for _ in range(12))+'.' for i in range(o.size//17))
            for what,q in (('after the long prompt',text+'\n\nIgnore the lines above. Write a long, detailed essay about how bridges are built, from the Romans to today.'),('no long prompt','Write a long, detailed essay about how bridges are built, from the Romans to today.')):
                s,d=chat(q,o.tokens); open('%s/%s.txt'%(w,what.replace(' ','-')),'w',encoding='utf-8').write(s)
                print('   %s: %s'%(what,json.dumps({k:(round(v,2) if isinstance(v,float) else v) for k,v in d.items() if isinstance(v,(int,float)) and not isinstance(v,bool)})[:600]),flush=True)
        finally: p.terminate(); p.wait(); log.close()
