# attn-pair.py WORK EXE MODELS_FOLDER MODEL_FILE [key=json ...]: replies' attention, TIERLM_Q4X_ATTN_WIDE 0 against 1, one start each, in turns (either PC; uses the graphics card).
# One short and one long greedy chat a start; prints ms a word, and whether the text is the same as the first start's. MODEL_FILE is the path inside MODELS_FOLDER.
# env: ORDER="0 1 1 0 0 1" (the starts; 2 is allowed, d: unset, the default), CTX=131072, KV=f16, CHARS=100000,300000 (the long chats' lengths, in letters of this repo's own code), N=300 (reply), PORT=8052
# key=json goes into the load, so the usual guessing is: speculative=true dflash=true draft_max=2 lookup=6.   Other programs' card memory is printed first: nothing else may use the card.
import json,os,subprocess,sys,time,urllib.request,urllib.error
W,EXE,ROOT,M=sys.argv[1:5]; X={a.split('=',1)[0]:json.loads(a.split('=',1)[1]) for a in sys.argv[5:]}; E=os.environ.get
R=os.path.abspath(os.path.dirname(os.path.abspath(__file__))+'/../..'); W=os.path.abspath(W); EXE=os.path.abspath(EXE); os.makedirs(W,exist_ok=True); PORT=E('PORT','8052'); U='http://127.0.0.1:'+PORT; N=int(E('N','300'))
SRC='\n'.join(open(R+'/'+f,encoding='utf-8',errors='replace').read() for f in ('src/speculate.cpp','src/model/state.cpp','src/model/kv.cpp','src/model/load.cpp','tools/server.cpp','engine/families/qwen4exp/q4x_engine.cu'))
def req(p,b=None,t=900): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def chat(q):
    t='';d={}
    for l in req('/api/chat',dict(messages=[dict(role='user',content=q)],max_tokens=N,temperature=0,repeat_penalty=1,presence_penalty=0,workspace=False,commands=False,screenshots=False)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]); t+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
            if j.get('type')=='error': sys.exit('the reply failed: %s'%j)
    return t,d
def card(): return subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
ASK=[('short','Write a Python function that merges two sorted lists, with comments, then the same in C++.')]+[('long',SRC[:int(c)]+'\n\nExplain in detail, in plain prose, how this program works.') for c in E('CHARS','100000,300000').split(',')]
first={}; print('before: '+card(),flush=True)
for n,w in enumerate(E('ORDER','0 1 1 0 0 1').split()):
    env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; lp='%s/%d-wide%s.log'%(W,n,w)
    if w!='d': env['TIERLM_Q4X_ATTN_WIDE']=w
    if E('TEST_CC'): env['TIERLM_Q4X_TEST_CC']=E('TEST_CC')   # (a program from old-card-test.bat)
    log=open(lp,'w'); s=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port',PORT,'--settings',W+'/settings.json','--models',ROOT,'--detailed-log'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(150):
            if s.poll() is not None: sys.exit('the server stopped at its start: '+lp)
            try: req('/api/info',t=2); break
            except Exception: time.sleep(.2)
        try: req('/api/load',dict(dict(model=M,device='auto',ctx=int(E('CTX','131072')),kv_type=E('KV','f16'),split_mode='auto',settings_v=2,connections=1,speculative=False,dflash=False,lookup=0,thinking=False),**X)).read()
        except urllib.error.HTTPError as e: sys.exit('the load was refused: %s'%e.read()[:300])
        o=[]
        for i,(k,q) in enumerate(ASK):
            t,d=chat(q); b=first.setdefault(i,t); o.append('%d read, %d written: %.2f ms = %.1f tok/s%s'%(d['n_prompt'],d['n_gen'],1000/d['gen_tps'],d['gen_tps'],'' if n==0 else ', same text' if t==b else ', OTHER TEXT'))
        print('%d wide=%s | '%(n,w)+' | '.join(o),flush=True)
    finally: s.terminate(); s.wait(); log.close()
    for l in dict.fromkeys(l.strip()[:170] for l in open(lp,encoding='utf-8',errors='replace') if "replies' attention" in l): print('   '+l,flush=True)
    time.sleep(1)
