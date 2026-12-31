# each load: settings -> seconds until the answer, and what it said (own settings file, port 8047)
import json,time,urllib.request,urllib.error,sys
B='http://127.0.0.1:8047'
M='C:/tierlm/models/'; D='C:/dev/models/'
Q=M+'unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'
def post(p,b,t=280):
    r=urllib.request.Request(B+p,json.dumps(b).encode(),{'Content-Type':'application/json'})
    try: return 200,json.load(urllib.request.urlopen(r,timeout=t))
    except urllib.error.HTTPError as e: return e.code,json.loads(e.read() or b'{}')
def load(name,path,ctx,kv,mb,**k):
    t=time.time(); c,j=post('/api/load',dict(model=path,ctx=ctx,kv_type=kv,vram_limit_mb=mb,**k)); s=time.time()-t
    print(f'{name} {ctx} {kv} card {mb or "whole"}: {c} in {s:.1f} s',(j.get('error') or '')[:420],flush=True)
    return c
def say():
    c,j=post('/v1/chat/completions',dict(messages=[{'role':'user','content':'What is the capital of France? One word.'}],max_tokens=60,temperature=0))
    print('   reply:',c,repr((j.get('choices') or [{}])[0].get('message',{}).get('content'))[:150],flush=True)
G=D+'gemma-3-4b-it-Q8_0.gguf'; W=D+'Qwen3-4B-Q8_0.gguf'; L=D+'GLM-4.7-Flash-Q4_K_M.gguf'
T=sys.argv[1]
S={'fit':(D,[('Qwen3 4B',W,40960,'q4_0',4500),('Qwen3 4B',W,8192,'f16',4500),('Gemma 4B',G,131072,'q8_0',4000),('Gemma 4B',G,65536,'f16',4000),('Qwen3 4B whole card',W,40960,'f16',0)]),
   'glm':(D,[('GLM Flash',L,131072,'q5_0',5000),('GLM Flash',L,49152,'f16',5000)]),
   'qwen':(M,[('Qwen4',Q,131072,'q8_0',5000),('Qwen4',Q,65536,'f16',5000)]),'qold':(M,[('Qwen4',Q,131072,'f16',5000)])}
S['ok']=(M,[('Qwen4',Q,131072,'f16',8000),('Qwen4 whole card',Q,131072,'f16',0)])
folder,L_=S[T]; post('/api/folder',{'folder':folder,'recursive':True})
for a in L_:
    if load(a[0],a[1].replace(folder,''),*a[2:])==200: say()
