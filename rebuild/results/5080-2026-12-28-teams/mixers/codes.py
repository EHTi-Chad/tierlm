# codes.py WORK EXE [KEY=VALUE env]: Qwen4 NVFP4 in the real server, 128K, f16, DFlash 4 and lookup on (so the drafter reads the streams a prompt leaves):
# a hidden code in 12 long texts (about 10,600 tokens, read in pieces of 4,096) and 6 short ones, greedy; then two code replies of 500 tokens, their speed.
# Run it under lock.sh. Prints misses, the counts, and the log's lines about the prompt path.
import json,os,re,subprocess,sys,time,urllib.request
W,EXE=sys.argv[1:3];R='C:/dev/tierlm-rebuild';U='http://127.0.0.1:8049';os.makedirs(W,exist_ok=True)
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')};env.update(x.split('=',1) for x in sys.argv[3:])
T=re.sub(r'\d{5,}','',''.join(open(R+f,encoding='utf-8').read() for f in('/docs/ARCHITECTURE.md','/README.md')))
p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',W+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=W,stdout=open(W+'/log.txt','w'),stderr=subprocess.STDOUT,env=env,creationflags=0x08000000)
def post(q,b):return urllib.request.urlopen(urllib.request.Request(U+q,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1200)
def chat(text,n,t=0):
    s='';d={};pt=0
    for l in post('/api/chat',dict(messages=[dict(role='user',content=text)],max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=t,top_p=.95,top_k=20,min_p=.05,repeat_penalty=1)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if 'prompt_tps' in j:pt=j['prompt_tps']
            if j.get('type') in('done','error'):d=dict(j);d['prompt_tps']=pt
    return s,d
try:
    for _ in range(150):
        try:urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception:time.sleep(.2)
    post('/api/load',dict(model='C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf',device='auto',ctx=131072,kv_type='f16',batch=0,threads=8,speculative=True,draft_max=4,dflash=True,lookup=4,split_mode='auto',settings_v=2,connections=1,hot_experts=True,live_experts=True,thinking=False)).read()
    ok={36000:0,1000:0};tot={36000:0,1000:0};tps=[]
    for k in range(18):
        n=36000 if k<12 else 1000;o=120000 if k==0 else (k*9173)%(len(T)-n);z=str(10007+k*2711);x=T[o:o+n]
        s,d=chat('Read this text.\n\n'+x[:n//3]+'\n\nRemember: the gate code is '+z+'.\n\n'+x[n//3:]+'\n\nWhat is the gate code hidden in the text? Answer with the number only.',100)
        g=z in s;ok[n]+=g;tot[n]+=1
        if n>1000 and d.get('prompt_tps'):tps.append(d['prompt_tps'])
        if not g:print('  miss',k,n,d.get('n_prompt'),z,repr(s[:140]),flush=True)
    r=[]
    for q in ('Write a complete Python command line todo app with a JSON file store.','Write a C++ class for a 3D vector with operators, length, dot and cross products, and a small test in main.'):
        s,d=chat(q,500);r.append('%.1f tok/s (%d tokens; starts %r)'%(d.get('gen_tps',0),d.get('n_gen',0) or d.get('n_tokens',0),s[:50]))
    print(os.path.basename(W),{n:f'{ok[n]}/{tot[n]}' for n in ok},'long prompts read at',' '.join('%.0f'%v for v in tps),'tok/s;','replies:',' | '.join(r),flush=True)
    post('/api/unload',{}).read();time.sleep(3)
finally:p.terminate();p.wait();time.sleep(3)
for l in open(W+'/log.txt',errors='replace'):
    if any(w in l for w in ('BF16','error','long prompts are read')):print(l.strip()[:300])
