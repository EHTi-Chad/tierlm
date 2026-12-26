# speed.py MODEL "name:ENV=V,.." ... -- key=json ...: prompt speed at four lengths and reply speed (two replies, greedy, 200 tokens), each set of switches in its own
# folder, so none inherits the memory another load measured. Prints one line a set; the replies are in <folder>/text.txt. MODELS: the models folder, EXE: the server, LENS: words in the prompts. Uses the graphics card.
import sys,os,json,time,subprocess,urllib.request,random
R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))).replace(chr(92),'/');U='http://127.0.0.1:8049';i=sys.argv.index('--');model=sys.argv[1];sets=sys.argv[2:i];kv=dict(x.split('=',1) for x in sys.argv[i+1:])
W='river stone lamp garden window copper morning letter bridge winter orange silver market forest'.split()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600)
def ask(t,n):
    s='';d={}
    for l in post('/api/chat',{'messages':[{'role':'user','content':t}],'temperature':0,'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True}):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type')=='done':d=j
            if j.get('type')=='error':print('ERROR',str(j)[:300])
    return s,d
for st in sets:
    name,_,e=st.partition(':');w='C:/dev/referee/dense/'+name;os.makedirs(w,exist_ok=True)
    env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')};env.update(x.split('=',1) for x in e.split(';' if ';' in e else ',') if x)
    log=open(w+'/log.txt','w');p=subprocess.Popen([os.environ.get('EXE',R+'/build-dev/tierlm-server.exe'),'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models',os.environ.get('MODELS','C:/dev/models'),'--detailed-log'],cwd=w,env=env,stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(100):
            try: urllib.request.urlopen(U+'/api/info',timeout=2);break
            except Exception: time.sleep(.2)
        b=dict(model=model,device='auto',ctx=8192,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',mailbox=True);b.update({k:json.loads(v) for k,v in kv.items()})
        post('/api/load',b).read();r=random.Random(5);out=[]
        for n in map(int,os.environ.get('LENS','100,900,2000,6000').split(',')):
            for k in range(2): s,d=ask('Count the words: '+' '.join(r.choice(W) for _ in range(n)),4);
            out.append('%d: %.0f'%(d.get('n_prompt',0),d.get('n_prompt',0)/max(d.get('prompt_s',1e-9),1e-9)))
        g=[ask(q,200) for q in ('Write a C++ class for a bank account, with comments.','Explain why the sky is blue, in detail.')]
        print('%-10s prompt %s | reply %s tok/s'%(name,', '.join(out),' '.join('%.1f'%d.get('gen_tps',0) for _,d in g)),flush=True)
        open(w+'/text.txt','w',encoding='utf-8').write('\n=====\n'.join(s for s,_ in g))
    finally: p.terminate();p.wait();log.close()
