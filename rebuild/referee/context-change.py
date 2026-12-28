# context-change.py EXE MODEL [NAME=VALUE ...] [setting=json ...]: the context size changed under a loaded model (POST /api/context), in the middle of a chat.
# A chat at 32K, then the same chat goes on at 64K and at 16K: each time it must still know the name from the first message. Then the sum of two numbers.
# Capital names go to the server, small ones to the load. Port 8047; uses the graphics card. About half a minute with a 9B model.
import json,os,subprocess,sys,time,urllib.request,urllib.error
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8047'; W=os.environ.get('AB_WORK','C:/dev/referee/ab')
A=[x.split('=',1) for x in sys.argv[3:]]
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600)
msgs=[]
def say(q):
    msgs.append({'role':'user','content':q}); s=''; tps=0
    for l in post('/api/chat',dict(messages=msgs,temperature=0,max_tokens=80,workspace=False,commands=False,screenshots=False,merge_tokens=True)):
        if not l.startswith(b'data: {'): continue
        j=json.loads(l[6:]); s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
        if j.get('type')=='done': tps=j.get('gen_tps',0)
        if j.get('type')=='error': s+=' ERROR '+str(j)[:300]
    msgs.append({'role':'assistant','content':s}); print('   %s  (%.0f tok/s)'%(s.strip().replace('\n',' '),tps),flush=True); return s
os.makedirs(W,exist_ok=True); env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; env.update(x for x in A if x[0].isupper())
log=open(W+'/context-change.log','w'); p=subprocess.Popen([sys.argv[1],'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',W+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
ok=True
try:
    for _ in range(200):
        if p.poll() is not None: raise SystemExit('the server stopped: '+W+'/context-change.log')
        try: urllib.request.urlopen(U+'/api/info',timeout=2); break
        except Exception: time.sleep(.3)
    post('/api/load',dict(model=sys.argv[2],device='auto',ctx=32768,kv_type='f16',batch=0,flash_attn=True,threads=8,thinking=False)|{k:json.loads(v) for k,v in A if not k.isupper()}).read()
    say('My cat is called Marmalade. Answer with OK only.')
    for c in (65536,16384):
        try: print('context %d: %s'%(c,post('/api/context',{'ctx':c}).read().decode()[:200]),flush=True)
        except urllib.error.HTTPError as e: print('context %d: REFUSED %s'%(c,e.read().decode()[:300])); ok=False
        ok='marmalade' in say('What is my cat called? The name only.').lower() and ok
    ok='42' in say('What is 17 + 25? The number only.') and ok
finally: p.terminate(); p.wait(); log.close()
print('RIGHT' if ok else 'WRONG')
