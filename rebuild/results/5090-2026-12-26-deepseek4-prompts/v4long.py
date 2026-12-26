import sys,subprocess,json,time,urllib.request,random,os
R='C:/dev/tierlm-rebuild';U='http://127.0.0.1:8049';w='C:/dev/referee/ds4-real';os.makedirs(w,exist_ok=True);log=open(w+'/log-long-'+sys.argv[1]+'.txt','w');t0=time.time()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900)
def ask(q,n,**k):
    s='';d={}
    b={'messages':[{'role':'user','content':q}],'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True};b.update(k)
    for l in post('/api/chat',b):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    return s,d
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_') or k in ('TIERLM_D4_PREFILL','TIERLM_POOL_PREFILL','TIERLM_Q4X_PREFILL_PROF')}
p=subprocess.Popen([R+'/build-gate-cu12.9/tierlm-server.exe','--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models','G:/Models','--detailed-log'],cwd=w,env=env,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    b=dict(model='unsloth/DeepSeek-V4-Flash/UD-IQ3_XXS/DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,thinking=False)
    post('/api/load',b).read();print('loaded, %.0f s'%(time.time()-t0),flush=True)
    T=open(R+'/HANDOFF.md',encoding='utf-8').read()+open(R+'/rebuild/LESSONS.md',encoding='utf-8').read()
    for at,n in((6000,4500),(20000,4500)):
        q,d=ask('Here are notes from a project.\n\n'+T[at:at+n]+'\n\nWrite a long, detailed explanation of these notes for a beginner.',800,temperature=0);print(sys.argv[1],d.get('n_prompt'),'tokens, %.1f s; reply %d tokens at %.1f tok/s'%(d.get('prompt_s',0),d.get('n_gen',0),d.get('gen_tps',0)),flush=True)
        q,d=ask('Write a complete C++ class for a bank account with tests, with comments.',400,temperature=0);print(sys.argv[1],'then a short prompt; reply %d tokens at %.1f tok/s'%(d.get('n_gen',0),d.get('gen_tps',0)),flush=True)
finally: p.terminate();p.wait();log.close()
