# speed.py MODEL CTX CHARS KV,KV,... TURNS [N]: the same long prompt and a greedy reply at each context memory type, in turns; no guessing. One model on the card at a time.
import json,subprocess,sys,time,urllib.request
M,ctx,chars,kvs,turns=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4].split(','),int(sys.argv[5]); N=int(sys.argv[6]) if len(sys.argv)>6 else 250
W='C:/dev/kv-side-out'; U='http://127.0.0.1:8051'
def req(p,b=None,t=170): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
txt=open('C:/dev/tierlm-rebuild/rebuild/referee/prompts/inside-tierlm-3d-50k.txt',encoding='utf-8').read()[:chars]+'\n\nExplain in detail, in plain prose, how this program works.'
log=open(W+'/speed.log','w'); s=subprocess.Popen([W+'/tierlm-server.exe','--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8051','--settings',W+'/settings.json','--models','C:/dev/models','--detailed-log'],cwd=W,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(60):
        if s.poll() is not None: sys.exit('server stopped at start: %s'%s.returncode)
        try: req('/api/info',t=2); break
        except Exception: time.sleep(.3)
    base=txt.split('\n\nExplain in detail')[0]; R={}
    for t in range(turns):
        for kv in (kvs if t%2==0 else kvs[::-1]):
            req('/api/load',dict(model=M,device='auto',ctx=ctx,kv_type=kv,threads=8,split_mode='auto',settings_v=2,connections=1,speculative=False,dflash=False,lookup=0,thinking=False)).read(); row=[]
            for f in (.05,.25,.5,1):                       # the same text, longer each time: only the new part is read
                T='';d={};t0=time.time()
                for l in req('/api/chat',dict(messages=[dict(role='user',content=base[:int(len(base)*f)]+'\n\nExplain in detail, in plain prose, how this program works.')],max_tokens=N,temperature=0,repeat_penalty=1,presence_penalty=0,workspace=False,commands=False)):
                    if l.startswith(b'data: {'):
                        j=json.loads(l[6:]); T+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
                row.append((d['n_prompt'],1000/d['gen_tps'])); R.setdefault(kv,[]).append(row[-1])
            (n0,m0),(n1,m1)=row[0],row[-1]
            print(kv.ljust(5),'turn',t+1,'  '.join('%d tok: %.1f ms (%.0f tok/s)'%(n,m,1000/m) for n,m in row),'| %.3f ms per 1,000 tokens'%((m1-m0)/(n1-n0)*1000),flush=True)
finally: s.terminate(); s.wait()
