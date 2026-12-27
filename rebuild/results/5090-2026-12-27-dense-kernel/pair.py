# pair.py OUT EXE MODEL CTX KV_GUESSES [starts]: TIERLM_Q4X_TC=0 and =1 in turns (0 1 1 0 ...), new server each; replies greedy, 500 tokens. Prints tok/s, tokens a check, ms a check.
import json,os,re,subprocess,sys,time,urllib.request
O,EXE,F,CTX,G=sys.argv[1:6];order=sys.argv[6].split(',') if len(sys.argv)>6 else ['0','1','1','0'];U='http://127.0.0.1:8049';R='C:/dev/tierlm-rebuild';G=int(G)
Q=['Write a complete C++ class for a bank account with deposits, withdrawals, interest and a history, with comments and tests.','Write a long essay about whales, at least 1000 words.','Write a Python module that parses CSV files by hand, with quotes and escapes, and tests for it.']
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=280)
for n,t in enumerate(order):
    w=O+'/tc'+t;os.makedirs(w,exist_ok=True);lp=w+'/log%d.txt'%n;log=open(lp,'w');env=dict(os.environ)
    if t!='x': env['TIERLM_Q4X_TC']=t
    p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models','G:/Models','--detailed-log'],cwd=w,stdout=log,stderr=log,env=env,creationflags=0x08000000)
    try:
        for _ in range(150):
            try: urllib.request.urlopen(U+'/api/info',timeout=2);break
            except Exception: time.sleep(.2)
        post('/api/load',dict(model=F,device='auto',ctx=int(CTX),kv_type='f16',batch=0,speculative=G>0,draft_max=max(G,1),dflash=G>0,lookup=0,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=False,thinking=False)).read()
        for q in Q:
            for l in post('/api/chat',dict(messages=[dict(role='user',content=q)],max_tokens=500,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0)): pass
    except Exception as e: print('ERROR',repr(e),getattr(e,'read',lambda:b'')()[:300])
    finally: p.terminate();p.wait();log.close()
    out=[]
    for l in open(lp,errors='replace'):
        m=re.search(r'reply: (\d+) tokens at ([\d.]+) tok/s',l)
        if m:
            c=re.search(r'([\d.]+) tokens per check',l);g=re.search(r'guessing ([\d.]+) ms, checking ([\d.]+)',l)
            out.append('%s tok/s'%m[2]+(' %s/check %s+%s ms'%(c[1],g[1],g[2]) if c and g else ''))
    print('TC=%s | %s'%(t,' | '.join(out)),flush=True);time.sleep(1)
