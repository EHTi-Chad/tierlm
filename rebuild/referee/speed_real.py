# speed_real.py EXE MODEL WORKDIR [N...]: 128K, 16-bit, sampling on, no guessing, experts following: three 800-token replies (code, code, essay), then prompts of about N
# tokens of this project's own notes with a question whose answer is known. MODELS: the models' folder. Uses the graphics card.
import subprocess,json,time,urllib.request,os,sys
R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));U='http://127.0.0.1:8049';exe,model,w=sys.argv[1:4];os.makedirs(w,exist_ok=True);log=open(w+'/speed.log','w');t0=time.time()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900)
def ask(q,n,**k):
    s='';d={};b={'messages':[{'role':'user','content':q}],'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True};b.update(k)
    for l in post('/api/chat',b):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    return s,d
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_') or k in os.environ.get('KEEP','').split(',')}
p=subprocess.Popen([exe,'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models',os.environ.get('MODELS','G:/Models'),'--detailed-log'],cwd=w,env=env,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    post('/api/load',dict(model=model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,thinking=False)).read();print('loaded, %.0f s'%(time.time()-t0),flush=True)
    for k,q in enumerate(['Write a complete C++ class for a bank account with tests, with comments.']*2+['Write a long essay about the history of lighthouses.']):
        s,d=ask(q,800,temperature=1,top_k=20,top_p=.95,min_p=.05,seed=k+1);print('reply %d: %.1f tok/s, %s tokens'%(k,d.get('gen_tps',0),d.get('n_gen')),flush=True);open(w+'/reply%d.txt'%k,'w',encoding='utf-8').write(s)
    text=''.join(open(R+'/docs/'+f,encoding='utf-8').read() for f in sorted(os.listdir(R+'/docs')) if f.endswith('.md'))
    for n in map(int,sys.argv[4:] or ['1000','4000','12000']):
        t=text[:n*4];a=len(t)//2;t=t[:a]+'\n\nNote: the gate code is 48213.\n\n'+t[a:]
        s,d=ask('Read these notes.\n\n'+t+'\n\nWhat is the gate code in the notes? Answer with the number only.',40,temperature=0);print(d.get('n_prompt'),'tokens, %.0f tok/s, %.1f s:'%(d.get('n_prompt',0)/max(d.get('prompt_s',1e-9),1e-9),d.get('prompt_s',0)),repr(s[-60:]),flush=True)
finally: p.terminate();p.wait();log.close()
