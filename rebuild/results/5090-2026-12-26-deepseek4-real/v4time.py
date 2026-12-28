import subprocess,json,time,urllib.request,random,os
R='C:/dev/tierlm-rebuild';U='http://127.0.0.1:8049';w='C:/dev/referee/ds4-real';os.makedirs(w,exist_ok=True);log=open(w+'/log.txt','w');t0=time.time()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900)
def ask(q,n,**k):
    s='';d={}
    b={'messages':[{'role':'user','content':q}],'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True};b.update(k)
    for l in post('/api/chat',b):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    return s,d
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}
p=subprocess.Popen([R+'/build-gate-cu12.9/tierlm-server.exe','--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models','G:/Models','--detailed-log'],cwd=w,env=env,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    b=dict(model='unsloth/DeepSeek-V4-Flash/UD-IQ3_XXS/DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,thinking=False)
    post('/api/load',b).read();print('loaded, %.0f s'%(time.time()-t0),flush=True)
    for k,q in enumerate(['Write a complete C++ class for a bank account with tests, with comments.']*2+['Write a long essay about the history of lighthouses.']):
        s,d=ask(q,800,temperature=1,top_k=20,top_p=.95,min_p=.05,seed=k+1);print('reply %d: %.1f tok/s, %s tokens'%(k,d.get('gen_tps',0),d.get('n_gen')),flush=True)
        open(w+'/reply%d.txt'%k,'w',encoding='utf-8').write(s)
    r=random.Random(7);W='river stone lamp garden window copper morning letter bridge winter orange silver market forest'.split()
    for n in(300,900):
        t=[r.choice(W) for _ in range(n)];t.insert(n//2,'. Remember: the gate code is 48213 . ')
        s,d=ask('Read this list of words. '+' '.join(t)+'\n\nWhat is the gate code hidden in the list? Answer with the number only.',40,temperature=0);print(d.get('n_prompt'),'tokens, %.1f tok/s, %.0f s:'%(d.get('n_prompt',0)/max(d.get('prompt_s',1e-9),1e-9),d.get('prompt_s',0)),repr(s[-60:]),flush=True)
finally: p.terminate();p.wait();log.close()
