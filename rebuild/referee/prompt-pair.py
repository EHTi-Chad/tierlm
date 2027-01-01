# prompt-pair.py WORK EXE MODELS_FOLDER MODEL_FILE [key=json ...]: long prompts read with different switches, one start each, in turns (uses the graphics card).
# A start: a short chat to warm the card, then READS long prompts (each begins differently, so nothing is reused), a hidden code to find in each, N tokens of reply.
# env: SETS="TIERLM_Q4X_PREFILL_PIECE=4096;TIERLM_Q4X_PREFILL_PIECE=8192" (a set's switches joined by +), ORDER="0 1 1 0", CHARS=206000, READS=2, N=300, WORDS=old (the first, unclear question: "the hidden code" in a text full of code), CTX=262144, KV=f16, PORT=8052
# The prompt's parts come from TIERLM_Q4X_PROMPT_TIMES=1; for the kernels' stages add TIERLM_Q4X_PREFILL_PROF=2 to a set (slower: not for a speed).
import json,os,subprocess,sys,time,urllib.request
W,EXE,ROOT,M=sys.argv[1:5]; X={a.split('=',1)[0]:json.loads(a.split('=',1)[1]) for a in sys.argv[5:]}; E=os.environ.get
R=os.path.abspath(os.path.dirname(os.path.abspath(__file__))+'/../..'); W=os.path.abspath(W); EXE=os.path.abspath(EXE); os.makedirs(W,exist_ok=True); PORT=E('PORT','8052'); U='http://127.0.0.1:'+PORT
SETS=E('SETS','TIERLM_Q4X_PREFILL_PIECE=4096;TIERLM_Q4X_PREFILL_PIECE=8192').split(';'); N=int(E('N','300')); CH=int(E('CHARS','206000'))
OLD=E('WORDS')=='old'; texts={}
SRC='\n'.join(open(R+'/'+f,encoding='utf-8',errors='replace').read() for f in ('src/speculate.cpp','src/model/state.cpp','src/model/kv.cpp','src/model/load.cpp','tools/server.cpp'))
def req(p,b=None,t=600): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def chat(q,n):
    t='';d={}
    for l in req('/api/chat',dict(messages=[dict(role='user',content=q)],max_tokens=n,temperature=0,repeat_penalty=1,presence_penalty=0,workspace=False,commands=False,screenshots=False)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]); t+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
            if j.get('type')=='error': sys.exit('the reply failed: %s'%j)
    return t,d
def card(): return subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
print('before: '+card(),flush=True)
for n,w in enumerate(E('ORDER','0 1 1 0').split()):
    env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; env['TIERLM_Q4X_PROMPT_TIMES']='1'; env.update(a.split('=',1) for a in SETS[int(w)].split('+') if a)
    lp='%s/%d-set%s.log'%(W,n,w); log=open(lp,'w'); s=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port',PORT,'--settings',W+'/settings.json','--models',ROOT,'--detailed-log'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(150):
            if s.poll() is not None: sys.exit('the server stopped at its start: '+lp)
            try: req('/api/info',t=2); break
            except Exception: time.sleep(.2)
        req('/api/load',dict(dict(model=M,device='auto',ctx=int(E('CTX','262144')),kv_type=E('KV','f16'),split_mode='auto',settings_v=2,connections=1,speculative=False,dflash=False,lookup=0,thinking=False),**X)).read()
        chat('Say hello.',16); print('%d %s | card %s'%(n,SETS[int(w)],card()),flush=True)
        for r in range(int(E('READS','2'))):
            code=('%s-%d'%(('heron','walnut','copper','violet')[r%4],4117+r*931) if OLD else str(20011+r*3137)); a=CH*(1+r)//(int(E('READS','2'))+2)
            t,d=chat('Text %d.\n'%r+SRC[:a]+('\n// The hidden code is %s.\n' if OLD else '\n\nRemember: the gate code is %s.\n\n')%code+SRC[a:CH]+('\n\nFirst write the hidden code found in the text, then explain in plain prose how this program works.' if OLD else '\n\nWhat is the gate code given in the text above? Write the number first, then explain in plain prose how this program works.'),N); first=texts.setdefault(r,t); new=d['n_prompt']-d['reused']
            open(W+'/%d-set%s-%d.txt'%(n,w,r),'w',encoding='utf-8').write(t)
            print('   %d new at %d tok/s | code %s | reply %.1f tok/s%s'%(new,new/d['prompt_s'],'found' if code in t else 'NOT FOUND: '+t[:80].replace('\n',' '),d['gen_tps'],'' if n==0 else ', same text' if t==first else ', OTHER TEXT'),flush=True)
    finally: s.terminate(); s.wait(); log.close()
    for l in open(lp,encoding='utf-8',errors='replace'):
        if 'prompt times:' in l or 'read' in l and 'tokens at once' in l or 'no room' in l or 'speculative:' in l: print('   '+l.strip()[:330],flush=True)
    time.sleep(1)
