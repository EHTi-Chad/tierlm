# every recommendation in a refusal is loaded in turn: none may be refused (small models, dry of replies)
import re
src=open('try2.py').read(); exec(src[:src.index("T=sys.argv[1]")])
post('/api/folder',{'folder':D,'recursive':True})
K={'32-bit':'f32','16-bit':'f16','8-bit':'q8_0','5-bit':'q5_0','4-bit':'q4_0'}; bad=n=0
def go(path,ctx,kv,mb,**k): return post('/api/load',dict(model=path.replace(D,''),ctx=ctx,kv_type=kv,vram_limit_mb=mb,**k))
for name,path,ctx,kv,mb,k in __import__('itertools').islice([('GLM',L,131072,'f16',5000,{}),('GLM',L,131072,'f16',7000,{}),('Qwen3',W,40960,'f16',4500,{}),('Qwen3 2 conns',W,20480,'f16',4500,{'parallel':2}),('Qwen3',W,40960,'f32',7000,{}),('Gemma',G,131072,'f16',3500,{}),('OLMoE',D+'OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf',4096,'f16',1500,{})],int(__import__('sys').argv[1]),int(__import__('sys').argv[2])):
    c,j=go(path,ctx,kv,mb,**k); e=j.get('error') or ''; print(name,ctx,kv,mb,k,c,e[-230:],flush=True)
    for w,num,u in re.findall(r'(\d+-bit) at (\d+)(K?)(?:[,.])',e.split('What fits:')[-1] if 'What fits' in e else ''):
        n+=1; c2,j2=go(path,int(num)*(1024 if u else 1),K[w],mb,**k); bad+=c2!=200; print('   ',w,num+u,c2,(j2.get('error') or '')[:200],flush=True)
print('recommended',n,'refused',bad)
