# glmcodes.py WORK EXE [KEY=VALUE env]: GLM-4.7-Flash, a hidden code in 24 long texts (about 10,600 tokens) and 8 short; answers saved
import json,os,re,subprocess,sys,time,urllib.request
W,EXE=sys.argv[1:3];R='C:/dev/tierlm-rebuild';U='http://127.0.0.1:8048';os.makedirs(W,exist_ok=True)
env=dict(os.environ);env.update(x.split('=',1) for x in sys.argv[3:])
T=re.sub(r'\d{5,}','',''.join(open(R+f,encoding='utf-8').read() for f in('/docs/ARCHITECTURE.md','/README.md')))
p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port','8048','--settings',W+'/settings.json','--models','C:/dev/models','--detailed-log'],cwd=W,stdout=open(W+'/log.txt','w'),stderr=subprocess.STDOUT,env=env,creationflags=0x08000000)
def post(q,b):return urllib.request.urlopen(urllib.request.Request(U+q,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1200)
try:
    for _ in range(150):
        try:urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception:time.sleep(.2)
    post('/api/load',dict(model='GLM-4.7-Flash-Q4_K_M.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,threads=8,speculative=True,draft_max=3,dflash=True,lookup=4,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=True,thinking=False)).read()
    ok={36000:0,1000:0};tot={36000:0,1000:0}
    for k in range(12):
        n=36000 if k<12 else 1000;o=120000 if k==0 else (k*9173)%(len(T)-n);z=str(10007+k*2711);x=T[o:o+n]
        s='';d={}
        for l in post('/api/chat',dict(messages=[dict(role='user',content='Read this text.\n\n'+x[:n//3]+'\n\nRemember: the gate code is '+z+'.\n\n'+x[n//3:]+'\n\nWhat is the gate code hidden in the text? Answer with the number only.')],max_tokens=100,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0)):
            if l.startswith(b'data: {'):
                j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
                if j.get('type') in('done','error'):d=j
        g=z in s;ok[n]+=g;tot[n]+=1
        if not g:print('  miss',k,n,d.get('n_prompt'),z,repr(s[:140]),flush=True)
    print(os.path.basename(W),{n:f'{ok[n]}/{tot[n]}' for n in ok},flush=True)
finally:p.terminate();p.wait();time.sleep(3)
