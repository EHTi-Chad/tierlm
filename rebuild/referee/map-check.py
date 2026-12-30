# map-check.py BIN_DIR MODELS_DIR MODEL TAG FIXED(0/1) N ROUNDS [ENV=V ...]: starts BIN_DIR/tierlm-server.exe on port 8064 (never his preview's), loads MODEL
# (a file inside MODELS_DIR; else "model not found"), writes ROUNDS greedy replies of N tokens and counts the expert picks that reach the page, their speed and
# a fingerprint of the text. FIXED=1: no guessing, VRAM experts don't move. CTX=262144 in the environment sets the context (else 131072), f16. Its folder: map-TAG
# beside where it is started. NOT RUN to the end yet (Dec 29): its one start stopped at the load, on a models folder that was not given.
import base64,collections,hashlib,json,os,shutil,struct,subprocess,sys,time,urllib.request
sys.stdout.reconfigure(encoding='utf-8',errors='replace')
B,MODELS,MODEL,tag,fx,N,R=sys.argv[1:8];fx=fx=='1';N=int(N);R=int(R);W=os.path.abspath('map-'+tag);PORT=8064;U='http://127.0.0.1:%d'%PORT
shutil.rmtree(W,ignore_errors=True);os.makedirs(W)
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')};env.update(x.split('=',1) for x in sys.argv[8:])
log=open(W+'/log.txt','w')
p=subprocess.Popen([B+'/tierlm-server.exe','--web',os.path.abspath(os.path.dirname(os.path.abspath(__file__))+'/../../web'),'--host','127.0.0.1','--port',str(PORT),'--settings',W+'/settings.json','--models',MODELS,'--detailed-log'],cwd=W,stdout=log,stderr=log,env=env,creationflags=0x08000000)
def post(q,b):return urllib.request.urlopen(urllib.request.Request(U+q,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600)
try:
    for _ in range(200):
        try:urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception:time.sleep(.2)
    try:r=post('/api/load',dict(model=MODEL,device='auto',ctx=int(os.environ.get('CTX','131072')),kv_type='f16',batch=0,threads=8,speculative=not fx,draft_max=4,dflash=not fx,lookup=0 if fx else 4,split_mode='auto',settings_v=2,connections=1,hot_experts=True,live_experts=not fx,thinking=False)).read().decode()
    except urllib.error.HTTPError as e:print(tag,'LOAD FAILED',e.read().decode()[:400]);raise SystemExit
    sp=[];hs=[]
    for i in range(R):
        s='';got=none=0;top=collections.Counter();pc=0;d={}
        for l in post('/api/chat',dict(messages=[dict(role='user',content=['Write a Python program that manages a small library of books, with comments.','Tell a long story about a lighthouse keeper.','Explain how rivers shape valleys, in detail.'][i%3])],max_tokens=N,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0,repeat_penalty=1,think=False)):
            if not l.startswith(b'data: {'):continue
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))
            if j.get('type')=='prompt':pc=sum(j['counts'])
            if j.get('type')=='tokens' and j.get('picks'):
                b=base64.b64decode(j['picks'])
                for e in struct.unpack('<%dH'%(len(b)//2),b):
                    if e==0xFFFF:none+=1
                    else:got+=1;top[e]+=1
            if j.get('type') in('done','error'):d=j
        sp.append(d.get('gen_tps',0));hs.append(hashlib.md5(s.encode()).hexdigest()[:8])
        print('%s reply %d: %d tokens %.1f tok/s | picks %d, missing %d, %d different experts, prompt picks %d | text %s'%(tag,i,d.get('n_gen',0),sp[-1],got,none,len(top),pc,hs[-1]),flush=True)
    print(tag,'mean %.1f tok/s'%(sum(sp)/len(sp)),'texts',' '.join(hs),flush=True)
finally:
    p.kill();p.wait()
