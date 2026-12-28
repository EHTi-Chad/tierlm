# pin.py ROUNDS NAME...: does a big model load, with the page file asked for (on) or not (off), in turns; then one question
import sys,os,time,subprocess,json,re,ctypes,urllib.request,urllib.error
sys.argv_=sys.argv; n=int(sys.argv[1]); names=sys.argv[2:]
src=open('C:/dev/tierlm-rebuild/rebuild/referee/every-model.py',encoding='utf-8').read().replace("os.path.abspath(__file__)","'C:/dev/tierlm-rebuild/rebuild/referee/every-model.py'")
src=src[:src.index('for n in sys.argv[3:]')]; a=sys.argv; sys.argv=['x','C:/dev/referee/n1227/pin/w','C:/dev/referee/n1227/cand/server-pin.exe']; exec(src)
class MS(ctypes.Structure): _fields_=[('l',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(k,ctypes.c_ulonglong) for k in 'tp ap tpf apf tv av ae'.split()]
def lim():
    m=MS(); m.l=ctypes.sizeof(m); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return '%.1f of %.1f'%(m.apf/1e9,m.tpf/1e9)
def one(name,on,i):
    f,g,live=M[name]; w='C:/dev/referee/n1227/pin/%s-%s-%d'%(name,'on' if on else 'off',i); os.makedirs(w,exist_ok=True); log=open(w+'/log.txt','w'); env=dict(os.environ,TIERLM_COMMIT_AHEAD='1' if on else '0')
    b0=lim(); p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models',G,'--detailed-log'],cwd=w,stdout=log,stderr=log,env=env,creationflags=0x08000000); ok='LOADED'; ans=''; t=time.time()
    try:
        for _ in range(150):
            try: urllib.request.urlopen(U+'/api/info',timeout=2);break
            except Exception: time.sleep(.2)
        post('/api/load',dict(model=f,device='auto',ctx=131072,kv_type='f16',batch=0,speculative=g>0,draft_max=g,dflash=g>0,lookup=0,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=bool(live),thinking=False)).read(); s,d=ask(ASK[0][0],200,temperature=0); ans='391' in s
        T=text(); s,d=ask('Read this.\n\n'+T[:36000]+'\n\nIn one word, what is this program called?',30,temperature=0); ans=(ans,'%d tok at %.0f tok/s'%(d.get('n_prompt',0),d.get('n_prompt',0)/max(d.get('prompt_s') or 1e-9,1e-9)))
    except urllib.error.HTTPError as e: ok='REFUSED '+e.read()[:300].decode(errors='replace')
    except Exception as e: ok=repr(e)
    s=time.time()-t; b1=lim(); p.terminate(); p.wait(); log.close(); time.sleep(4)
    print('%s %s %d: before %s | %s %.0f s %s | during %s | after %s'%(name,'on ' if on else 'off',i,b0,ok,s,ans,b1,lim()),flush=True)
    for l in open(w+'/log.txt',errors='replace'):
        if re.search(r'^\S+\s+RAM: |pin host|loading again|kept free, from',l): print('     ',l.strip()[:230],flush=True)
for i in range(n):
    for name in names:
        for on in ([False,True] if i%2==0 else [True,False]): one(name,on,i)
