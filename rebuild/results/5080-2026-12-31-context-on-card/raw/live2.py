import sys
src=open('try2.py').read().replace('8047',sys.argv[1]); exec(src[:src.index("T=sys.argv[1]")])
post('/api/folder',{'folder':D,'recursive':True})
def r(): c,j=post('/v1/chat/completions',dict(messages=[{'role':'user','content':'What is the capital of France? One word.'}],max_tokens=60,temperature=0)); return c,str(j.get('error') or j['choices'][0]['message']['content'])[:260]
for ctx,kv,mb in [(16384,'q4_0',4500),(8192,'f16',0),(16384,'q8_0',5000)]:
    c,j=post('/api/load',dict(model=W.replace(D,''),ctx=ctx,kv_type=kv,vram_limit_mb=mb)); print(ctx,kv,mb,c,r(),post('/api/context',{'ctx':ctx*2}),r(),flush=True)
