# leak.py WORK EXE [KEY=VALUE env ...]: is card memory given back at unload? One server, the model loaded and unloaded N (env, default 4) times,
# a short prompt read each time; the card's used memory (nvidia-smi, the whole card: other programs' use is in it) after each unload.
# With TIERLM_Q4X_PREFILL_BF16=1 the inject rows (5.3 MB, bf_wi) have no r_free in the engine's code: this measures it. Run under lock.sh.
import json,os,subprocess,sys,time,urllib.request
W,EXE=sys.argv[1:3];R='C:/dev/tierlm-rebuild';PORT=os.environ.get('PORT','8051');U='http://127.0.0.1:'+PORT;os.makedirs(W,exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')};env.update(x.split('=',1) for x in sys.argv[3:])
p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port',PORT,'--settings',W+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=W,stdout=open(W+'/log.txt','w'),stderr=subprocess.STDOUT,env=env,creationflags=0x08000000)
def post(q,b):return urllib.request.urlopen(urllib.request.Request(U+q,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800)
def used():return int(subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()[0])
T=open(R+'/README.md',encoding='utf-8').read()[:6000]
v=[]
try:
    for _ in range(150):
        try:urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception:time.sleep(.2)
    v.append(used())
    for i in range(int(os.environ.get('N','4'))):
        post('/api/load',dict(model='C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,threads=8,speculative=True,draft_max=4,dflash=True,lookup=4,split_mode='auto',settings_v=2,connections=1,hot_experts=True,live_experts=True,thinking=False)).read()
        for l in post('/api/chat',dict(messages=[dict(role='user',content=T+'\n\nName the program this text is about, in one word.')],max_tokens=8,workspace=False,commands=False,screenshots=False,temperature=0)):pass
        post('/api/unload',{}).read();time.sleep(4);v.append(used())
    print(os.path.basename(W),'card memory used, MiB: before any load',v[0],'; after each unload',' '.join(map(str,v[1:])),'; from the first unload to the last: %+d MiB over %d more loads'%(v[-1]-v[1],len(v)-2),flush=True)
finally:p.terminate();p.wait();time.sleep(3)
print(sum('streams as BF16, the inject' in l for l in open(W+'/log.txt',errors='replace')),'loads said the streams are BF16')
