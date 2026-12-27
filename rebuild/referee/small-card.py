# small-card.py WORK EXE MODE NAME [KEY=VALUE ...]: a model through the real server on a made-believe small card (uses the graphics card). Port 8048.
# MODE use: load, a code reply, a long prompt with a hidden code, an essay; tune: Find the fastest settings, timed; speed: six code and six essay replies;
# prompts: texts of about 300 to 10,000 tokens, each with a hidden code, then a code and an essay reply. MODELS=folder (else G:/Models); NAME may be a .gguf in it. The card's used memory is read all along, so
# "left" is what the limit still had free at its fullest. KEY in capitals: a switch for the server; else a setting of the load (JSON). Models: every-model.py's names.
import json,os,re,subprocess,sys,threading,time,urllib.request
sys.argv_=sys.argv[:];W,EXE,MODE,NAME=sys.argv[1:5];R=os.path.abspath(os.path.dirname(os.path.abspath(__file__))+'/../..').replace('\\','/');U='http://127.0.0.1:8048'
src=open(R+'/rebuild/referee/every-model.py',encoding='utf-8').read();ns={};exec(src[src.index("S,Q="):src.index("ASK=")],{},ns);M=ns['M'];CODE=re.search(r"^CODE='(.*)'$",src,re.M)[1]
A=[x.split('=',1) for x in sys.argv[5:]];env=dict(os.environ);env.update(x for x in A if x[0].isupper());SET={k:json.loads(v) for k,v in A if not k.isupper()}
LIM=SET.get('vram_limit_mb',0);w=W;os.makedirs(w,exist_ok=True)
q=lambda:int(subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,creationflags=0x08000000).stdout.split()[0])
TOT=int(subprocess.run(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()[0]);base=0;peak=[0];stop=[0];marks={}
def watch():
    p=subprocess.Popen(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits','--loop-ms=200'],stdout=subprocess.PIPE,text=True,creationflags=0x08000000)
    for l in p.stdout:
        try:peak[0]=max(peak[0],int(l))
        except ValueError:pass
        if stop[0]:break
    p.kill()
def mark(n):time.sleep(.5);marks[n]=(LIM or TOT)-(peak[0]-base);peak[0]=0
def post(p,b,t=2400):return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def ask(t,n,**k):
    s='';d={}
    for l in post('/api/chat',dict(messages=[dict(role='user',content=t)],max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True)|k):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    return s,d
log=open(w+'/log.txt','w',encoding='utf-8');f,g,live=M[NAME] if NAME in M else (NAME,3,1);r=dict(run=os.path.basename(w))
p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port','8048','--settings',w+'/settings.json','--models',os.environ.get('MODELS','G:/Models'),'--detailed-log'],cwd=w,stdout=log,stderr=log,env=env,creationflags=0x08000000)
th=threading.Thread(target=watch,daemon=True);th.start();SM=dict(temperature=1,top_k=20,top_p=.95,min_p=.05)
try:
    for _ in range(150):
        try:urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception:time.sleep(.2)
    urllib.request.urlopen(U+'/api/devices',timeout=20).read();time.sleep(1);base=q()   # (what CUDA takes to start isn't the model's: the limit counts from here)
    b=dict(model=f,device='auto',ctx=131072,kv_type='f16',batch=0,threads=8,speculative=True,draft_max=3,dflash=True,lookup=4,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=True,thinking=False)|SET;t=time.time()
    if MODE=='tune':
        ev=[]
        for l in post('/api/autotune',b|SM):
            if l.startswith(b'data: '):
                j=json.loads(l[6:]);ev.append(j)
                if j['type']=='result':print('  %5.0f s  %6.1f  %s'%(time.time()-t,j['tps'],j['label']),flush=True)
        r['seconds']=round(time.time()-t);d=ev[-1];s=d.get('settings',{});r['end']=d['type'];r['why']=d.get('message');r['tps']=d.get('tps');r['chosen']={k:s.get(k) for k in('live_experts','hot_experts','threads','speculative','draft_max','draft_cost')};r['approx']=d.get('approx');mark('tuning')
    elif MODE=='prompts':
        post('/api/load',b).read();r['load_s']=round(time.time()-t);mark('load');T=re.sub(r'\d{5,}','',open(R+'/docs/ARCHITECTURE.md',encoding='utf-8').read()+open(R+'/README.md',encoding='utf-8').read());r['prompts']=[]
        for i,(n,z) in enumerate(((1000,'48213'),(4000,'70926'),(9000,'31857'),(36000,'59402'))):
            x=T[i*40000:i*40000+n];s,d=ask('Read this text.\n\n'+x[:n//3]+'\n\nRemember: the gate code is '+z+'.\n\n'+x[n//3:]+'\n\nWhat is the gate code hidden in the text? Answer with the number only.',100,temperature=0)
            r['prompts'].append([d.get('n_prompt'),round(d.get('n_prompt',0)/max(d.get('prompt_s') or 1e-9,1e-9)),z in s])
        mark('prompts')
        for k,t in(('code',CODE),('essay','Write a long essay about whales, at least 1000 words.')):s,d=ask(t,700,seed=1,**SM);r[k]=round(d.get('gen_tps',0),1);open(w+'/'+k+'.txt','w',encoding='utf-8').write(s)
        mark('replies')
    elif MODE=='speed':
        post('/api/load',b).read();r['load_s']=round(time.time()-t);r['code']=[];r['essay']=[]
        for sd in range(1,7):
            for k,t in(('code',CODE),('essay','Write a long essay about whales, at least 1000 words.')):s,d=ask(t,700,seed=sd,**SM);r[k].append(round(d.get('gen_tps',0),1))
    else:
        post('/api/load',b).read();r['load_s']=round(time.time()-t);mark('load')
        s,d=ask(CODE,700,seed=1,**SM);r['code']=round(d.get('gen_tps',0),1);open(w+'/code.txt','w',encoding='utf-8').write(s);mark('code')
        T=re.sub(r'\d{5,}','',open(R+'/docs/ARCHITECTURE.md',encoding='utf-8').read())[:SET.get('_',9000)]
        s,d=ask('Read this text.\n\n'+T[:3000]+'\n\nRemember: the gate code is 48213.\n\n'+T[3000:]+'\n\nWhat is the gate code hidden in the text? Answer with the number only.',100,temperature=0)
        r['prompt']=[d.get('n_prompt'),round(d.get('n_prompt',0)/max(d.get('prompt_s') or 1e-9,1e-9)),'48213' in s];mark('prompt')
        s,d=ask('Write a long essay about whales, at least 1000 words.',500,seed=2,**SM);r['essay']=round(d.get('gen_tps',0),1);open(w+'/essay.txt','w',encoding='utf-8').write(s);mark('essay')
        i=json.load(urllib.request.urlopen(U+'/api/info',timeout=9));r['hot']=i.get('hot_experts');r['vision']=i.get('vision')
except Exception as e:r['error']=repr(e)+(' '+e.read()[:300].decode(errors='replace') if hasattr(e,'read') else '')
finally:
    r['alive']=p.poll() is None;p.terminate();p.wait();stop[0]=1;log.close()
r['left_mb']=marks;L=[re.sub(r'^\d\d:\d\d:\d\d\s+','',x) for x in open(w+'/log.txt',encoding='utf-8',errors='replace').read().splitlines()]
r['engine_loads']=sum(x.startswith('engine: ready') for x in L);print(json.dumps(r));print('\n'.join('   | '+x[:230] for x in L if re.match(r'VRAM|engine: ready|engine: long|engine: a prompt|vision|loaded|tierlm stopped|autotune: measured',x)))
open(os.path.dirname(w.rstrip('/'))+'/small-card.jsonl','a',encoding='utf-8').write(json.dumps(r)+'\n');time.sleep(2)
