# fill-chat.py WORK EXE NAME KV [KEY=VALUE ...]: one chat that nearly fills 128K of context memory on a made-believe small card (vram_limit_mb=7150), for the prompt
# reader's memory lent to experts (TIERLM_PROMPT_LEND): a text of about 60,000 tokens with a hidden code, a second of about 50,000, a short question about the first. Uses the card. Port 8049.
import json,os,re,subprocess,sys,time,urllib.request
W,EXE,NAME,KV=sys.argv[1:5];EXE=os.path.abspath(EXE);R=os.path.abspath(os.path.dirname(os.path.abspath(__file__))+'/../..').replace('\\','/');U='http://127.0.0.1:8049';os.makedirs(W,exist_ok=True)
A=[x.split('=',1) for x in sys.argv[5:]];env=dict(os.environ,TIERLM_LEND_LOG='1');env.update(x for x in A if x[0].isupper());SET={k:json.loads(v) for k,v in A if not k.isupper()}
post=lambda p,b:urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800)
log=open(W+'/log.txt','w',encoding='utf-8')
p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',W+'/settings.json','--models',os.environ.get('MODELS','C:/dev/models'),'--detailed-log'],cwd=W,stdout=log,stderr=log,env=env,creationflags=0x08000000)
M=[]
def ask(t,n=60):
    M.append(dict(role='user',content=t));s='';d={}
    for l in post('/api/chat',dict(messages=M,max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    M.append(dict(role='assistant',content=s));return s,d
try:
    for _ in range(150):
        try:urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception:time.sleep(.2)
    post('/api/load',dict(model=NAME,device='auto',ctx=131072,kv_type=KV,batch=0,threads=8,speculative=True,draft_max=3,dflash=True,lookup=4,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=True,thinking=False,vram_limit_mb=7150)|SET).read()
    T=re.sub(r'\d{5,}','',''.join(open(R+'/'+f,encoding='utf-8').read() for f in('docs/ARCHITECTURE.md','README.md','docs/API.md','docs/FAQ.md','docs/GETTING_STARTED.md','docs/CONSOLE.md','docs/BUILD.md')))
    a,b=T[:210000],T[210000:380000]
    for q,z in((a[:70000]+'\n\nRemember: the gate code is 48213.\n\n'+a[70000:]+'\n\nWhat is the gate code? Answer with the number only.','48213'),
               (b[:90000]+'\n\nRemember: the door code is 70926.\n\n'+b[90000:]+'\n\nWhat is the door code? Answer with the number only.','70926'),
               ('Here is one more note, nothing to do with codes: '+T[400:1500]+'\n\nNow: what was the gate code in the first text? Answer with the number only.','48213')):
        s,d=ask(q);print('prompt %s (%s read) %.0f tok/s, reply %.1f tok/s, %s %r %s'%(d.get('n_prompt'),d.get('n_prompt',0)-(d.get('n_reused') or d.get('reused') or 0),d.get('n_prompt',0)/max(d.get('prompt_s') or 1e-9,1e-9),d.get('gen_tps',0),'RIGHT' if z in s else 'WRONG',s[:40],d.get('message','')),flush=True)
except Exception as e:print('ERROR',repr(e),e.read()[:300] if hasattr(e,'read') else '')
finally:print('still running:',p.poll() is None);p.terminate();p.wait();log.close()
