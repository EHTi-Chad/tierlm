# guess_real.py EXE MODEL WORKDIR GUESSES [name=value ...]: a model's own draft block, several numbers of guesses in turns in ONE load. 128K, 16-bit, prompt lookup off. Uses the graphics card.
#   GUESSES: e.g. 0,2,3,0,2,3 (0: none; the block stays loaded). block=0: the load leaves the block out (GUESSES must be 0s): what a user without guessing has.
#   n=800 temp=1 prompts=code,essay warm=1 (a first 300-token reply that isn't counted). hold=1: the experts stay where they are, and the texts of one prompt are compared (use temp=0).
import subprocess,json,time,urllib.request,os,sys
R=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))));U='http://127.0.0.1:8049';exe,model,w,gs=sys.argv[1:5];o=dict(n='800',temp='1',prompts='code,essay',warm='1',hold='0',block='1');o.update(x.split('=',1) for x in sys.argv[5:])
P={'code':'Write a complete C++ class for a bank account with tests, with comments.','essay':'Write a long essay about the history of lighthouses.','sum':'What is 17 + 25? Then write two short sentences about the sea.'}
T=''.join(open(R+'/docs/'+f,encoding='utf-8').read() for f in sorted(os.listdir(R+'/docs')) if f.endswith('.md'))[:48000]
P['long']='Read these notes.\n\n'+T[:24000]+'\n\nNote: the gate code is 48213.\n\n'+T[24000:]+'\n\nWhat is the gate code in the notes? Answer with the number, then sum up the notes.'   # (about 14,000 tokens)
os.makedirs(w,exist_ok=True);log=open(w+'/guess.log','w');t0=time.time();n,temp=int(o['n']),float(o['temp']);texts={};sums={}
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900)
def ask(q,n,seed):
    s='';d={};b={'messages':[{'role':'user','content':q}],'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True,'temperature':temp,'top_k':20,'top_p':.95,'min_p':.05,'seed':seed}
    for l in post('/api/chat',b):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    if d.get('type')!='done': print('NO REPLY:',d,flush=True)
    return s,d
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_') or k in os.environ.get('KEEP','').split(',')}
if o['hold']=='1': env.update(TIERLM_LIVE_PER_LAYER='0',TIERLM_LEND_VRAM='0')
p=subprocess.Popen([exe,'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models',os.environ.get('MODELS','G:/Models'),'--detailed-log'],cwd=w,env=env,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(100):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    post('/api/load',dict(model=model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=o['block']=='1',draft_max=2,dflash=False,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,thinking=False)).read();print('loaded, %.0f s'%(time.time()-t0),flush=True)
    if o['warm']=='1': ask(P['code'],300,99)
    for t,g in enumerate(map(int,gs.split(','))):
        if o['block']=='1': post('/api/spec',dict(speculative=g>0,draft_max=max(1,g),lookup=0)).read()
        for k in o['prompts'].split(','):
            s,d=ask(P[k],n,t+1);sp=d.get('spec') or {};c=sp.get('checks',0)
            print('%d guesses, %s: %.1f tok/s, %s tokens%s'%(g,k,d.get('gen_tps',0),d.get('n_gen'),', %.2f words a check, %d of %d guesses kept'%(d['n_gen']/c,sp['accepted'],sp['drafted']) if c else '')+(', prompt of %d read at %.0f tok/s, code %s'%(d['n_prompt'],d['n_prompt']/max(d.get('prompt_s',0),1e-9),'found' if '48213' in s else 'NOT FOUND') if k=='long' else ''),flush=True)
            open(w+'/%d-g%d-%s.txt'%(t,g,k),'w',encoding='utf-8').write(s);texts.setdefault(k,[]).append((g,s));sums.setdefault((g,k),[]).append(d.get('gen_tps',0))
    for (g,k),v in sorted(sums.items()): print('average, %d guesses, %s: %.1f of %d'%(g,k,sum(v)/len(v),len(v)))
    if temp==0:
        for k,v in texts.items(): print(k,'texts the same as the first:',[(g,s==v[0][1] or 'differs at letter %d of %d'%(next((i for i,(a,b) in enumerate(zip(s,v[0][1])) if a!=b),min(len(s),len(v[0][1]))),len(s))) for g,s in v[1:]])
finally: p.terminate();p.wait();log.close()
