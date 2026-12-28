# rep.py EXE SWITCH MODEL...: reply speed with SWITCH=0 and without it, in turns (off on on off), greedy, no guessing, 128K f16, 700 tokens of code and of an essay
import json,os,subprocess,sys,time,urllib.request
EXE,SW=sys.argv[1:3];W='C:/dev/referee/n1227/rep';os.makedirs(W,exist_ok=True);U='http://127.0.0.1:8049'
src=open('C:/dev/tierlm-rebuild/rebuild/referee/every-model.py',encoding='utf-8').read();ns={};exec(src[src.index("S,Q="):src.index("ASK=")],{},ns);M=ns['M']
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600)
def ask(q,n):
    s='';d={}
    for l in post('/api/chat',dict(messages=[dict(role='user',content=q)],max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    return s,d
for name in sys.argv[3:]:
    R={0:[],1:[]};T={0:[],1:[]}
    for on in (0,1,1,0):
        env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}
        if not on: env[SW]='0'
        log=open(W+'/log.txt','w');p=subprocess.Popen([EXE,'--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8049','--settings',W+'/s.json','--models','G:/Models'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
        try:
            for _ in range(150):
                try: urllib.request.urlopen(U+'/api/info',timeout=2);break
                except Exception: time.sleep(.2)
            post('/api/load',dict(model=M[name][0],device='auto',ctx=131072,kv_type='f16',batch=0,speculative=False,dflash=False,lookup=0,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=False,thinking=False)).read()
            ask('Hello',20)
            for q in ('Write a complete C++ class for a bank account, with comments and tests.','Write a long essay about whales.'):
                s,d=ask(q,700);R[on].append(d.get('gen_tps',0));T[on].append(s)
        except Exception as e: print(name,'ERROR',repr(e),e.read()[:200] if hasattr(e,'read') else '')
        finally: p.terminate();p.wait();log.close()
    a,b=sum(R[0])/max(1,len(R[0])),sum(R[1])/max(1,len(R[1]));print('%-10s off %s | on %s | %+.1f%% (%.3f ms a word less) | same text %s'%(name,' '.join('%.1f'%x for x in R[0]),' '.join('%.1f'%x for x in R[1]),100*(b/max(a,1e-9)-1),1000/max(a,1e-9)-1000/max(b,1e-9),T[0]==T[1]),flush=True)
