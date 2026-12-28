# long.py FOLDER key=json ...: one load at 128K, an 800-token reply twice (sampling on, as the chat page), then the hidden code at two lengths
import subprocess,json,time,urllib.request,os,random,sys
R='C:/dev/tierlm-rebuild';U='http://127.0.0.1:8049';w='C:/dev/referee/dense/'+sys.argv[1];os.makedirs(w,exist_ok=True);log=open(w+'/log2.txt','w');t0=time.time()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=500)
def ask(q,n,**k):
    s='';d={}
    b={'messages':[{'role':'user','content':q}],'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True};b.update(k)
    for l in post('/api/chat',b):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    return s,d
p=subprocess.Popen([R+'/build-release/tierlm-server.exe','--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models','C:/dev/models','--detailed-log'],cwd=w,stdout=log,stderr=log)
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    b=dict(model='Qwen3-Coder-Next-Q4_K_M.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',mailbox=True);b.update({k:json.loads(v) for k,v in(x.split('=',1) for x in sys.argv[2:])})
    post('/api/load',b).read();print('loaded, %.0f s'%(time.time()-t0),flush=True)
    for k in range(2):
        s,d=ask('Write a complete C++ class for a bank account with tests, with comments.',800,temperature=1,top_k=20,top_p=.95,min_p=.05,seed=k+1);print('800-token reply: %.1f tok/s, %s tokens'%(d.get('gen_tps',0),d.get('n_gen',d.get('n_tokens','?'))),flush=True)
        open(w+'/reply%d.txt'%k,'w',encoding='utf-8').write(s)
    r=random.Random(7);W='river stone lamp garden window copper morning letter bridge winter orange silver market forest'.split()
    for n in(900,12000,28000):
        t=[r.choice(W) for _ in range(n)];t.insert(n//2,'. Remember: the gate code is 48213 . ')
        s,d=ask('Read this list of words. '+' '.join(t)+'\n\nWhat is the gate code hidden in the list? Answer with the number only.',400,temperature=0);print(d.get('n_prompt'),'tokens, %.0f tok/s:'%(d.get('n_prompt',0)/max(d.get('prompt_s',1e-9),1e-9)),repr(s[-60:]),flush=True)
finally: p.terminate();p.wait();log.close()
