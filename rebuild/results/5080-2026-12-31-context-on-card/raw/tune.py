# Find the fastest settings: with context that can't fit (must stop at once), and with some that do (must finish)
import re,json,time,sys
src=open('try2.py').read(); exec(src[:src.index("T=sys.argv[1]")])
def tune(name,path,folder,ctx,kv,mb,**k):
    t=time.time(); b=dict(model=path.replace(folder,''),ctx=ctx,kv_type=kv,vram_limit_mb=mb,threads=8,**k)
    r=urllib.request.Request(B+'/api/autotune',json.dumps(b).encode(),{'Content-Type':'application/json'}); n=0; last=None
    for l in urllib.request.urlopen(r,timeout=280):
        if l.startswith(b'data: '):
            j=json.loads(l[6:]); n+=j['type']=='result'
            if j['type'] in('done','error'): last=j
    print(f"tune {name} {ctx} {kv} card {mb}: {time.time()-t:.1f} s, {n} results, {(last or {}).get('type')}: {json.dumps(last)[:330]}",flush=True)
    i=json.load(urllib.request.urlopen(B+'/api/info')); print('   loaded after:',i.get('loaded'),i.get('kv_type'),i.get('ctx') or i.get('max_ctx'),flush=True)
O=D+'OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf'
if sys.argv[1]=='d':
    post('/api/folder',{'folder':D,'recursive':True})
    tune('Qwen3 4B',W,D,40960,'f16',4500); tune('GLM',L,D,131072,'f16',5000); tune('Qwen3 4B',W,D,40960,'q4_0',4500); say(); tune('GLM',L,D,65536,'f16',7000); say()
else:
    post('/api/folder',{'folder':M,'recursive':True})
    tune('Qwen4',Q,M,131072,'f16',5000); tune('Qwen4',Q,M,131072,'f16',8000,draft_max=3); say()
