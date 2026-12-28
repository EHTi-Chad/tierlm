# conns.py: several replies at once (Connections), one program, one model.
#   python conns.py EXE MODEL [key=json ...] [--conns 1,2,4] [--n 300] [--temp 0] [--set NAME=TIERLM_X=0,...] [--ctx 32768] [--tag T]
#   For each number of connections: a load, then that many different prompts asked together, then the same again (the second round is the one to
#   read: the first includes setting the card up). Prints each reply's speed, all of them together, and the log's lines on who computed the steps.
#   --long: one of the prompts is long (about 2,000 tokens), so its reading and the others' words meet.
#   --late: the replies start 1.5 s apart, so the number running changes on the way.
# Every reply is saved (AB_WORK, default C:/dev/referee/conns) to be read, and with --temp 0 compared with the same prompt's reply alone (--conns 1,...):
#   how many characters are the same from the start. Greedy texts may part where two words are nearly as likely; nonsense or a mixed-up answer is a bug.
# --ctx is each connection's own. A server of its own on port 8047. Uses the graphics card: one test at a time.
import argparse,json,os,shutil,subprocess,threading,time,urllib.error,urllib.request
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8047'
MODELS=os.environ.get('MODELS','C:/tierlm/models'); WORK=os.environ.get('AB_WORK','C:/dev/referee/conns')
P=['Write a Python class for a bank account with deposits, withdrawals and a history. Comment every method.',
   'Write me a long essay about whales.',
   'Explain step by step how a bicycle stays upright, for a curious ten year old.',
   'List the planets of the solar system in order, with three facts about each.',
   'Write a C++ function that sorts a vector of strings by length, then explain it line by line.',
   'Tell a story about a lighthouse keeper who finds a map.',
   'Describe how bread is made, from wheat to the loaf.',
   'Write an SQL schema for a small library, with example queries.']
LONG='Summarise this in ten plain sentences:\n\n'+open(REPO+'/README.md',encoding='utf-8').read()[:8000]
a=argparse.ArgumentParser(); a.add_argument('exe'); a.add_argument('model'); a.add_argument('kv',nargs='*'); a.add_argument('--conns',default='1,2,4'); a.add_argument('--n',type=int,default=300)
a.add_argument('--temp',type=float,default=0.0); a.add_argument('--set',default='none',dest='sw'); a.add_argument('--ctx',type=int,default=32768); a.add_argument('--tag',default=''); a.add_argument('--rounds',type=int,default=2)
a.add_argument('--long',action='store_true'); a.add_argument('--late',action='store_true'); o=a.parse_args()
def post(path,b,t=1800): return urllib.request.urlopen(urllib.request.Request(U+path,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
os.makedirs(WORK,exist_ok=True)
name,env=(o.sw.split('=',1)[0],dict(x.split('=',1) for x in o.sw.split('=',1)[1].split(','))) if '=' in o.sw else (o.sw,{})
USE,KEPT=WORK+'/tierlm-usage',WORK+'/tierlm-usage-start'
if os.path.isdir(USE) and not os.path.isdir(KEPT): shutil.copytree(USE,KEPT)
def reply(i,q,out,wait):
    time.sleep(wait); t0=time.time(); txt=''; last=None; first=None; err=''
    try:
        for l in post('/api/chat',{'messages':[{'role':'user','content':q}],'temperature':o.temp,'max_tokens':o.n,'workspace':False,'commands':False,'screenshots':False,'top_p':.95,'top_k':20,'min_p':.05,'repeat_penalty':1,'presence_penalty':0,'merge_tokens':True}):
            if not l.startswith(b'data: {'): continue
            j=json.loads(l[6:]); new=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if new and first is None: first=time.time()
            txt+=new
            if j.get('type')=='done': last=j
            if j.get('type')=='error': err=str(j)[:300]
    except Exception as x: err=repr(x)[:300]
    out[i]=dict(txt=txt,last=last,t0=t0,first=first or time.time(),end=time.time(),err=err)
alone={}
for k in [int(x) for x in o.conns.split(',')]:
    e={a:b for a,b in os.environ.items() if not a.startswith('TIERLM_')}; e.update(env); e['TIERLM_BATCH_LOG']='1'
    if os.path.isdir(KEPT): shutil.rmtree(USE,ignore_errors=True); shutil.copytree(KEPT,USE)
    lp='%s/%s%s-c%d.log'%(WORK,o.tag,name,k); log=open(lp,'w')
    p=subprocess.Popen([o.exe,'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',WORK+'/settings.json','--models',MODELS,'--detailed-log'],cwd=WORK,env=e,stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(200):
            if p.poll() is not None: raise SystemExit('the server stopped: '+lp)
            try: urllib.request.urlopen(U+'/api/info',timeout=2); break
            except Exception: time.sleep(.3)
        b=dict(model=o.model,device='auto',ctx=o.ctx,connections=k,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,threads=8,thinking=False)
        b.update({x.split('=',1)[0]:json.loads(x.split('=',1)[1]) for x in o.kv}); t0=time.time()
        try: post('/api/load',b).read()
        except urllib.error.HTTPError as x: print('%d connections: LOAD FAILED %s'%(k,x.read().decode()[:400])); continue
        print('%s, %d connection%s: loaded in %.0f s'%(name,k,'' if k==1 else 's',time.time()-t0),flush=True)
        qs=P[:max(k,1)] if k>1 else P[:max(int(x) for x in o.conns.split(','))]
        if o.long: qs[-1]=LONG
        for r in range(o.rounds):
            out={}
            if k==1:
                for i,q in enumerate(qs): reply(i,q,out,0)
            else:
                th=[threading.Thread(target=reply,args=(i,q,out,1.5*i if o.late else 0)) for i,q in enumerate(qs)]
                for t in th: t.start()
                for t in th: t.join()
            n=0
            for i in range(len(qs)):
                x=out[i]; d=x['last'] or {}; n+=d.get('n_gen',0)
                open('%s/%s%s-c%d-r%d-%d.txt'%(WORK,o.tag,name,k,r+1,i),'w',encoding='utf-8').write(x['txt'])
                if k==1 and r==0: alone[i]=x['txt']
                w=alone.get(i); same=next((j for j,(c,g) in enumerate(zip(x['txt'],w)) if c!=g),min(len(w),len(x['txt']))) if w is not None else -1
                print('   round %d, reply %d: %4d tok %6.1f tok/s, first word %.2f s%s%s'%(r+1,i,d.get('n_gen',0),d.get('gen_tps',0),x['first']-x['t0'],'' if w is None else ', same as alone for %d of %d characters'%(same,len(w)),'  ERROR '+x['err'] if x['err'] else ''),flush=True)
            if k>1: print('   round %d, all together: %.1f tok/s (%d tokens, first word to last)'%(r+1,n/max(1e-3,max(x['end'] for x in out.values())-min(x['first'] for x in out.values())),n),flush=True)
    finally:
        p.terminate(); p.wait(); log.close()
    seen=set()
    for l in open(lp,encoding='utf-8',errors='replace'):
        if any(w in l for w in ('engine:','experts: ','RAM pool:','VRAM lent',"ggml's card code",'connections:')) and l not in seen: seen.add(l); print('      '+l.strip()[:230])
    b=[l.strip() for l in open(lp,encoding='utf-8',errors='replace') if l.startswith('batcher:')]
    for l in b[-3:]: print('      '+l)
