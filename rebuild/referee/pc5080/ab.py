import subprocess,json,time,urllib.request,os
U='http://127.0.0.1:8049';w='C:/dev/referee/ds4/ab';os.makedirs(w,exist_ok=True)
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=100)
res={}
for r in range(3):
  for name,exe in((('old','C:/dev/referee/full/tierlm-server.exe'),('new','C:/dev/tierlm-rebuild/build-release/tierlm-server.exe'))[::1 if r%2==0 else -1]):
    log=open(w+'/log.txt','w')
    p=subprocess.Popen([exe,'--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8049','--settings',w+'/s.json','--models','C:/dev/models'],cwd=w,stdout=log,stderr=log)
    try:
        for _ in range(100):
            try: urllib.request.urlopen(U+'/api/info',timeout=2);break
            except Exception: time.sleep(.2)
        for m in('olmoe-ab-nvfp4.gguf','OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf'):
            post('/api/load',dict(model=m,device='auto',ctx=4096,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',mailbox=True)).read()
            for k in range(4):
                for l in post('/api/chat',dict(messages=[{'role':'user','content':'Write a long story about a lighthouse, at least 2000 words.'}],max_tokens=800,workspace=False,commands=False,screenshots=False,temperature=0)):
                    if l.startswith(b'data: {'):
                        j=json.loads(l[6:])
                        if j.get('type')=='done' and k: res.setdefault((m[:9],name),[]).append((round(j['gen_tps'],1),j.get('n_gen')))
    finally: p.terminate();p.wait();log.close()
for k in sorted(res): v=[a for a,_ in res[k]]; print(k,v,'middle %.1f'%sorted(v)[len(v)//2],'tokens',set(b for _,b in res[k]))
