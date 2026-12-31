# a loaded model changed into a setting that can't fit; and one that can
src=open('try2.py').read(); exec(src[:src.index("T=sys.argv[1]")])
post('/api/folder',{'folder':D,'recursive':True})
def info(): i=json.load(urllib.request.urlopen(B+'/api/info')); return i.get('loaded'),i.get('kv_type'),i.get('ctx') or i.get('max_ctx')
def ld(ctx,kv,mb): print('load',ctx,kv,mb,post('/api/load',dict(model=W.replace(D,''),ctx=ctx,kv_type=kv,vram_limit_mb=mb))[0],info())
ld(8192,'f16',4500); c,j=post('/api/kvtype',{'kv_type':'f32'}); print('to f32',c,str(j)[:260],info())
ld(16384,'q8_0',4500); c,j=post('/api/kvtype',{'kv_type':'q4_0'}); print('to q4_0',c,str(j)[:200],info()); say()
print('longer, live',post('/api/context',{'ctx':32768}),info()); say()
