# zip-chat.py FOLDER MODEL [server options] [TIERLM_X=...]: starts the server in an unpacked zip on port 8077 with settings of its own, asks two questions, prints replies and log.
# Q1=1: the first question only; NT=n: reply length. Uses the card.
import subprocess,sys,os,time,json,urllib.request as U
d=sys.argv[1]; model,extra=sys.argv[2],sys.argv[3:]
env=dict(os.environ,TIERLM_ENGINE='2',TIERLM_Q4X_HC_READ='1',TIERLM_Q4X_EXP2='1',TIERLM_Q4X_ROUTER2='1',TIERLM_Q4X_DENSE2='1',TIERLM_Q4X_Q8S='0',TIERLM_DRAFT_COST='1')
for x in [e for e in extra if e.startswith('TIERLM_')]: k,v=x.split('=',1); env[k]=v
extra=[e for e in extra if not e.startswith('TIERLM_')]
log=open(d+'/chk.log','w'); t=time.time()
p=subprocess.Popen([d+'/tierlm-server.exe',model,'--port','8077','--settings',d+'/chk-settings.json','--web',d+'/web','--no-thinking','--detailed-log']+extra,cwd=d,env=env,stdout=log,stderr=subprocess.STDOUT)
B='http://127.0.0.1:8077'
try:
    while True:
        try: U.urlopen(B+'/v1/models',timeout=2).read(); break
        except Exception:
            if p.poll() is not None or time.time()-t>150: print('did not start',p.poll()); sys.exit(1)
            time.sleep(1)
    print('page bytes',len(U.urlopen(B+'/').read()),'up after %.0f s'%(time.time()-t))
    doc=open('C:/dev/tierlm-rebuild/README.md',encoding='utf-8').read()[:4500]
    for q in (lambda a: a[:1] if os.environ.get('Q1') else a)(['Write a Python function that returns the n-th prime, with a short explanation.','Summarise this in three sentences:\n\n'+doc]):
        t0=time.time(); r=json.load(U.urlopen(U.Request(B+'/v1/chat/completions',json.dumps(dict(messages=[dict(role='user',content=q)],max_tokens=int(os.environ.get('NT','300')))).encode(),{'Content-Type':'application/json'}),timeout=120))
        u=r.get('usage',{}); print('---',u.get('prompt_tokens'),'in',u.get('completion_tokens'),'out %.1f s'%(time.time()-t0)); mm=r['choices'][0]['message']; print('THINKING:',str(mm.get('reasoning_content') or mm.get('reasoning') or '')[:500]); print('REPLY:',(mm['content'] or '')[:700])
finally:
    p.terminate(); p.wait()
print('=== log'); print('\n'.join(l[:220] for l in open(d+'/chk.log',errors='replace').read().splitlines() if any(w in l.lower() for w in ('ram pool','lent','ssd','cpu level','avx','drafter','dflash','engine:','error','failed','tok/s','vram:'))))
