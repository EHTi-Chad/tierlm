# probe.py TAG NAME NCHAT [KEY=VAL ...]: load a model, print the raw answer to NCHAT short questions. Capitals: environment; else load settings (JSON)
import json,os,re,subprocess,sys,time,urllib.request,urllib.error
T='C:/dev/referee/n1227/tester/probe/';tag,name,nc=sys.argv[1],sys.argv[2],int(sys.argv[3]);A=[x.split('=',1) for x in sys.argv[4:]]
src=open('C:/dev/tierlm-rebuild/rebuild/referee/every-model.py',encoding='utf-8').read();ns={};exec(src[src.index("S,Q="):src.index("ASK=")],{},ns);f,g,live=ns['M'][name]
w=T+tag;os.makedirs(w,exist_ok=True);env=dict(os.environ);env.update(a for a in A if a[0].isupper());U='http://127.0.0.1:8049';log=open(w+'/log.txt','w')
p=subprocess.Popen(['C:/dev/referee/n1227/cand/tierlm-server.exe','--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models','G:/Models','--detailed-log'],cwd=w,stdout=log,stderr=log,env=env,creationflags=0x08000000)
def post(u,b): return urllib.request.urlopen(urllib.request.Request(U+u,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900)
try:
    for _ in range(150):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    b=dict(model=f,device='auto',ctx=131072,kv_type='f16',batch=0,speculative=g>0,draft_max=g,dflash=g>0,lookup=0,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=bool(live),thinking=False)
    b.update({k:json.loads(v) for k,v in A if not k.isupper()});t=time.time();post('/api/load',b).read();print(tag,'LOADED %.0f s'%(time.time()-t))
    for i in range(nc):
        r=post('/api/chat',dict(messages=[dict(role='user',content='Name the capital of Australia in one word.')],max_tokens=40,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0)).read().decode(errors='replace');print('  RAW',r[:700].replace('\n',' '))
except urllib.error.HTTPError as e: print(tag,'FAILED',e.read()[:300])
except Exception as e: print(tag,'FAILED',repr(e))
finally: p.terminate();p.wait();log.close()
print('  ',[re.sub(r'^\S+\s+','',l.strip())[:110] for l in open(w+'/log.txt',errors='replace') if re.search('pinned|pinning|error|stopp|expert .* no place',l)][:6],flush=True)
