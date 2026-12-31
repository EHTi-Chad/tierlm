# ab.py MODEL CTX CHARS KV,KV WIDE,WIDE [N]: the same long chat with the old (0) and new (1) attention, one server a setting, in turns; the greedy texts compared.
import json,os,subprocess,sys,time,urllib.request,hashlib
M,ctx,chars,kvs,ws=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4].split(','),sys.argv[5].split(','); N=int(sys.argv[6]) if len(sys.argv)>6 else 120
W='C:/dev/kv-side-out'; U='http://127.0.0.1:8051'; EXE=os.environ.get('EXE','C:/dev/kv-side/build-dev/tierlm-server.exe'); ARM={'0':{},'1':{'TIERLM_Q4X_ATTN_WIDE':'1'},'84':{'TIERLM_Q4X_ATTN_WIDE':'1','TIERLM_Q4X_ATT_SPLIT':'84'}}; X=json.loads(os.environ.get('SET','{}'))
def req(p,b=None,t=100): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
base=open('C:/dev/tierlm-rebuild/rebuild/referee/prompts/inside-tierlm-3d-50k.txt',encoding='utf-8').read()[:chars]; T={}
for turn,w in enumerate(ws):
    log=open(W+'/ab.log','a'); s=subprocess.Popen([EXE,'--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8051','--settings',W+'/settings.json','--models',os.environ.get('ROOT','C:/dev/models'),'--detailed-log'],cwd=W,env=dict(os.environ,**ARM[w]),stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(60):
            if s.poll() is not None: sys.exit('server stopped at start: %s'%s.returncode)
            try: req('/api/info',t=2); break
            except Exception: time.sleep(.2)
        for kv in kvs:
            r=json.loads(req('/api/load',dict(dict(model=M,device='auto',ctx=ctx,kv_type=kv,threads=8,split_mode='auto',settings_v=2,connections=1,speculative=False,dflash=False,lookup=0,thinking=False),**X)).read()); row=[]
            for f in (.05,1):
                t='';d={}
                for l in req('/api/chat',dict(messages=[dict(role='user',content=base[:int(len(base)*f)]+'\n\nExplain in detail, in plain prose, how this program works.')],max_tokens=N,temperature=0,repeat_penalty=1,presence_penalty=0,workspace=False,commands=False)):
                    if l.startswith(b'data: {'):
                        j=json.loads(l[6:]); t+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
                row.append((d['n_prompt'],1000/d['gen_tps'])); k=(kv,f); same='' if k not in T else ' same' if T[k]==t else ' DIFFERENT'; T.setdefault(k,t); row[-1]+=(same,)
            (n0,m0,e0),(n1,m1,e1)=row
            print({'0':'old   ','1':'new   ','84':'new+84'}[w],kv.ljust(5),'%d tok: %.1f ms%s   %d tok: %.1f ms = %.0f tok/s%s | %.3f ms per 1,000'%(n0,m0,e0,n1,m1,1000/m1,e1,(m1-m0)/(n1-n0)*1000),flush=True)
    finally: s.terminate(); s.wait()
