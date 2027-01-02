# ask.py WORK [key=json ...]: Nemotron 3 Ultra through the real server: load, then short questions, greedy. env: TIERLM_* go to the server; CTX, KV, ASK (how many questions), N
import ctypes,json,os,subprocess,sys,threading,time,urllib.request
sys.stdout.reconfigure(encoding='utf-8',errors='replace')
W=os.path.abspath(sys.argv[1]); os.makedirs(W,exist_ok=True); X={a.split('=',1)[0]:json.loads(a.split('=',1)[1]) for a in sys.argv[2:]}; E=os.environ.get; R='C:/dev/tierlm-rebuild'; U='http://127.0.0.1:8053'
M=E('MODEL') or 'unsloth/NVIDIA-Nemotron-3-Ultra-550B-A55B-GGUF/UD-Q2_K_XL/NVIDIA-Nemotron-3-Ultra-550B-A55B-UD-Q2_K_XL-00001-of-00006.gguf'
class MS(ctypes.Structure): _fields_=[('len',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in('tp','ap','tpf','apf','tv','av','aev')]
def mem():
    m=MS(); m.len=ctypes.sizeof(MS); ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.ap>>20
low=[mem()]
def watch():
    n=0
    while True:
        a=mem(); low[0]=min(low[0],a); n=n+1 if a<1500 else 0; time.sleep(.5)
        if n>40 and 's' in globals(): print('STOPPED: RAM under 1.5 GB for 20 s',flush=True); s.kill(); os._exit(3)
threading.Thread(target=watch,daemon=True).start()
def req(p,b=None,t=3600): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def card(): return subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
print(time.strftime('%T'),'before: card',card(),'| RAM free',low[0],'MB',flush=True)
env=dict(os.environ); env['TIERLM_PLACEMENT_RECORD']=W+'/plan.txt'; log=open(W+'/log.txt','w')
s=subprocess.Popen([R+'/build-gate-cu12.9/tierlm-server.exe','--web',R+'/web','--host','127.0.0.1','--port','8053','--settings',W+'/settings.json','--models','G:/Models','--detailed-log'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(100):
        try: req('/api/info',t=2); break
        except Exception: time.sleep(.2)
    t0=time.time()
    try: r=req('/api/load',dict(dict(model=M,device='auto',ctx=int(E('CTX','131072')),kv_type=E('KV','f16'),split_mode='auto',settings_v=2,connections=1,speculative=False,dflash=False,lookup=0,thinking=False),**X)).read().decode('utf-8','replace')
    except urllib.error.HTTPError as e: r='HTTP %d '%e.code+e.read().decode('utf-8','replace')
    print(time.strftime('%T'),'load %.0f s:'%(time.time()-t0),r[-700:],'| card',card(),'| least RAM free',low[0],'MB',flush=True)
    if s.poll() is not None: sys.exit('the server stopped')
    for q in ['What is the capital of France? Answer in one sentence.','What is 17 times 23? Answer with the number only.','Explain in three sentences why the sky is blue.'][:int(E('ASK','3'))]:
        t='';d={};t1=time.time()
        for l in req('/api/chat',dict(messages=[dict(role='user',content=q)],max_tokens=int(E('N','80')),temperature=0,repeat_penalty=1,presence_penalty=0,workspace=False,commands=False,screenshots=False)):
            if l.startswith(b'data: {'):
                j=json.loads(l[6:]); t+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else '')
                if j.get('type') in('done','error'): d=j
        print(time.strftime('%T'),'%.0f s'%(time.time()-t1),{k:d.get(k) for k in('type','n_prompt','prompt_s','n_gen','gen_tps','error')},'\n   Q:',q,'\n   A:',repr(t),flush=True)
    print('least RAM free',low[0],'MB | card',card(),flush=True)
finally:
    s.terminate(); s.wait(); log.close()
