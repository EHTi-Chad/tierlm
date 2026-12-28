# needle.py MODEL CTX WORDS...: a code hidden in the middle of a long prompt, asked for at the end (greedy)
import sys,os,json,time,subprocess,urllib.request,random
R='C:/dev/tierlm-rebuild';U='http://127.0.0.1:8049';W='river stone lamp garden window copper morning letter bridge winter orange silver market forest'.split()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600)
w='C:/dev/referee/moe/needle';os.makedirs(w,exist_ok=True);log=open(w+'/log.txt','w')
p=subprocess.Popen([R+'/build-dev/tierlm-server.exe','--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models','C:/dev/models','--detailed-log'],cwd=w,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    post('/api/load',dict(model=sys.argv[1],device='auto',ctx=int(sys.argv[2]),kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',mailbox=True)).read();r=random.Random(7)
    for n in map(int,sys.argv[3:]):
        t=[r.choice(W) for _ in range(n)];t.insert(n//2,'. Remember: the gate code is 48213 . ');s='';d={}
        for l in post('/api/chat',{'messages':[{'role':'user','content':'Read this list of words. '+' '.join(t)+'\n\nWhat is the gate code hidden in the list? Answer with the number only. /no_think'}],'temperature':0,'max_tokens':60,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True}):
            if l.startswith(b'data: {'):
                j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
                if j.get('type')=='done':d=j
        print(d.get('n_prompt'),'tokens, %.0f tok/s:'%(d.get('n_prompt',0)/max(d.get('prompt_s',1e-9),1e-9)),repr(s[:200]),flush=True)
finally: p.terminate();p.wait();log.close()
