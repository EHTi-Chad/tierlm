# srv.py NAME key=json ...: Inkling 2 through the real server: short chats with known answers, two 800-token replies (sampling on), prompts with a hidden code. TIERLM_INK=1 is set here
import subprocess,json,time,urllib.request,os,sys
R='C:/dev/tierlm-rebuild';U='http://127.0.0.1:8049';w='C:/dev/referee/ink/srv/'+sys.argv[1];os.makedirs(w,exist_ok=True);log=open(w+'/log.txt','w');t0=time.time()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=500)
def ask(q,n,**k):
    s='';d={}
    b={'messages':[{'role':'user','content':q}],'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True};b.update(k)
    for l in post('/api/chat',b):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    return s,d
p=subprocess.Popen([R+'/build-dev/tierlm-server.exe','--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models','C:/dev/models','--detailed-log'],cwd=w,stdout=log,stderr=log,env=dict(os.environ,TIERLM_INK='1'))
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    b=dict(model='Inkling-2-Mini-UD-Q8_K_XL.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',mailbox=True);b.update({k:json.loads(v) for k,v in(x.split('=',1) for x in sys.argv[2:])})
    print(post('/api/load',b).read()[-300:]);print('loaded, %.0f s'%(time.time()-t0),flush=True)
    for q in('What is 17 times 23? Answer with the number only.','Name the capital of Australia in one word.'):
        s,d=ask(q,400,temperature=0);print(repr(s[-120:]),d.get('n_gen'),d.get('error',''),flush=True)
    for k,q in enumerate(('Write a complete C++ class for a bank account with tests, with comments.','Write a long essay about whales, at least 1000 words.')):
        s,d=ask(q,800,temperature=1,top_k=20,top_p=.95,min_p=.05,seed=k+1);print('800-token reply: %.1f tok/s, %s tokens'%(d.get('gen_tps',0),d.get('n_gen',d.get('n_tokens','?'))),flush=True)
        open(w+'/reply%d.txt'%k,'w',encoding='utf-8').write(s)
    T=open(R+'/rebuild/LESSONS.md',encoding='utf-8').read()+open(R+'/HANDOFF.md',encoding='utf-8').read()+open(R+'/STATUS.md',encoding='utf-8').read()
    for n in(3000,30000,90000):
        t=T[:n//2]+'\n\nRemember: the gate code is 48213.\n\n'+T[n//2:n]
        s,d=ask('Read this text.\n\n'+t+'\n\nWhat is the gate code hidden in the text? Answer with the number only.',400,temperature=0);print(d.get('n_prompt'),'tokens, %.0f tok/s:'%(d.get('n_prompt',0)/max(d.get('prompt_s',1e-9),1e-9)),repr(s[-60:]),flush=True)
    s,d=ask('Write a complete C++ class for a bank account with tests, with comments.',800,temperature=1,top_k=20,top_p=.95,min_p=.05,seed=1);print('after the long prompts: %.1f tok/s, %s tokens'%(d.get('gen_tps',0),d.get('n_gen')),flush=True)
finally: p.terminate();p.wait();log.close()
