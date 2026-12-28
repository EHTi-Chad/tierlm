# days.py OUT EXE FOLDER FILE CTX [ENV=V ...]: 60 questions, each about one day of its own new text of about 6,000 tokens (nothing of it cached), greedy; how many are right. Uses the graphics card.
import json,os,subprocess,sys,time,urllib.request
O,EXE,D,F,CTX=sys.argv[1:6];env=dict(os.environ);env.update(x.split('=',1) for x in sys.argv[6:]);U='http://127.0.0.1:8047';R='C:/dev/tierlm-rebuild';os.makedirs(O,exist_ok=True)
def req(p,b=None,t=280): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def chat(q,n):
    X='';d={}
    for l in req('/api/chat',dict(messages=[dict(role='user',content=q)],max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0,top_k=20,top_p=.95,min_p=.05,repeat_penalty=1,presence_penalty=0)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);X+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else '');d=j if j.get('type')=='done' else d
    return X,d
W=['north','east','south','west'];log=open(O+'/log.txt','w',encoding='utf-8')
s=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port','8047','--settings',O+'/s.json','--models',D,'--detailed-log'],cwd=O,stdout=log,stderr=log,env=env,creationflags=0x08000000)
try:
    for _ in range(150):
        try: req('/api/info',t=2);break
        except Exception: time.sleep(.2)
    req('/api/load',dict(model=F,device='auto',ctx=int(CTX),kv_type='f16',batch=0,speculative=False,lookup=0,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=False,thinking=False)).read()
    ok=0;miss=[];np=0;ps=0
    for k in range(60):
        a=1000+k*37;day=a+3+(k*61)%205      # (the wind by a rule that doesn't follow the day's number evenly)
        w=lambda i:W[(i*i//3+i//7+k)%4]
        t=' '.join('On day %d the keeper wrote that %d boats passed, the wind was %s and the lamp burned %d litres.'%(i,i*7%23,w(i),i*3%11) for i in range(a,a+214))+' What was the wind on day %d? Answer with one word.'%day
        x,d=chat(t,12);np+=d.get('n_prompt',0);ps+=d.get('prompt_s',0);g=w(day) in x.lower();ok+=g
        if not g: miss.append((k,day,w(day),x.strip()[:20]))
    print('%-22s right %d of 60 | %d tokens a prompt, %d tok/s | wrong: %s'%(os.path.basename(O),ok,np//60,np/max(ps,1e-9),miss[:12]),flush=True);json.dump(dict(ok=ok,miss=miss),open(O+'/r.json','w'))
finally: s.terminate();s.wait();time.sleep(1)
