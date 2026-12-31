src=open('try2.py').read(); exec(src[:src.index("T=sys.argv[1]")])
post('/api/folder',{'folder':D,'recursive':True})
def ask(ms): c,j=post('/v1/chat/completions',dict(messages=ms,max_tokens=40,temperature=0)); return (j.get('choices') or [{}])[0].get('message',{}).get('content') or str(j)[:200]
for name,p,ctx,kv,mb in [('part in RAM',W,16384,'q4_0',4500),('all on the card',W,16384,'f16',0),('experts in RAM',L,32768,'f16',7000)]:
    print(name,post('/api/load',dict(model=p.replace(D,''),ctx=ctx,kv_type=kv,vram_limit_mb=mb))[0])
    m=[{'role':'user','content':'My code word is heron-42. Answer only OK.'}]; m+=[{'role':'assistant','content':ask(m)},{'role':'user','content':'What is my code word? Only the word.'}]
    for to in (ctx//2,ctx*2): c,j=post('/api/context',{'ctx':to}); print('  to',to,c,str(j.get('error') or j)[:200],'| then:',repr(ask(m))[:80],flush=True)
