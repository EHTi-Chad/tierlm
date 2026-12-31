# cases.py EXE [old]: a server, one load a case (one at a time on the card): the limit, a longer context live, and a reply after it. old: TIERLM_LIMIT_LIVE=0
import json,os,subprocess,sys,time,urllib.request,urllib.error
U='http://127.0.0.1:8049'; W='C:/dev/referee/limit-bars'; old='old' in sys.argv; env=dict(os.environ,**({'TIERLM_LIMIT_LIVE':'0'} if old else {}))
def req(p,b=None,t=60):
    r=urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'})
    try: x=urllib.request.urlopen(r,timeout=t); return x.status,x.read().decode()
    except urllib.error.HTTPError as e: return e.code,e.read().decode()
log=open(W+('/old.log' if old else '/cases.log'),'w'); s=subprocess.Popen([sys.argv[1],'--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8049','--settings',W+'/settings.json','--models','C:/dev/models','--detailed-log'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
mb=lambda x:round((x or 0)/1048576)
def ask(): return '42' in req('/api/chat',dict(messages=[dict(role='user',content='What is 17 + 25? Answer with the number only.')],max_tokens=20,temperature=0,workspace=False,commands=False))[1]
def show(t): i=json.loads(req('/api/info')[1]); print('  ',t,'ctx',i['ctx'],'limit',mb(i['vram_limit']),'tierlm',mb(i['mem']['vram']),'lent',mb(i['vram']['lent']),'free',mb(i['vram']['free']),'OVER' if i['vram_limit'] and i['mem']['vram']>i['vram_limit'] else '',flush=True)
L='Llama-3.2-3B-Instruct-Q8_0.gguf'; O='OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf'
C=[(L,8192,6000,[16384,65536,4096])] if old else [(L,8192,6000,[12288,16384,65536,4096]),(L,8192,0,[65536]),(L,8192,60000,[65536]),(O,4096,3500,[2048,4096]),(L,131072,5000,[])]
try:
    for _ in range(60):
        try: urllib.request.urlopen(U+'/api/info',timeout=2); break
        except Exception: time.sleep(.3)
    for M,ctx,lim,wants in C:
        t=time.time(); c,r=req('/api/load',dict(model='C:/dev/models/'+M,device='auto',ctx=ctx,kv_type='f16',threads=8,split_mode='auto',settings_v=2,connections=1,vram_limit_mb=lim,speculative=False,dflash=False,thinking=False,hot_experts=M==O,live_experts=M==O))
        print(M[:12],ctx,'limit',lim,'load',c,'%.0f s'%(time.time()-t),'' if c==200 else r[:330])
        if c!=200: continue
        print('   right:',ask()); show('loaded')
        for w in wants:
            j=json.loads(req('/api/context?ctx=%d'%w)[1]); c,r=req('/api/context',dict(ctx=w)); print('  ',w,'live',j['live'],'by_limit',j['by_limit'],'room',mb(j['vram_room']),'change',mb(j['vram_change']),'| POST',c,j.get('why',''))
            if c==200: print('   right:',ask()); show('after')
finally: s.terminate(); s.wait()
