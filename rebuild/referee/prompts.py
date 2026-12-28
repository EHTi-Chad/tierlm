# prompts.py EXE MODEL [key=json ...] --set own= --set ggml=TIERLM_OWN_PROMPTS=0 [--sizes 300,2000,8000] [--turns 1]: how fast prompts of several
# lengths are read, by each set of switches in turns, and whether the answer to a question at the text's end is right. The text is made of numbered
# lines with a few secret codes in it; the model is asked for two of them, so a prompt read wrongly shows. Every prompt is new (nothing kept from the last
# one) and each size is read twice, the first being the warm-up. Server, folders and rules: as ab.py. Uses the graphics card.
import argparse,json,os,random,subprocess,time,urllib.error,urllib.request
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8047'
MODELS=os.environ.get('MODELS','C:/tierlm/models'); WORK=os.environ.get('AB_WORK','C:/dev/referee/prompts'); os.makedirs(WORK,exist_ok=True)
a=argparse.ArgumentParser(); a.add_argument('exe'); a.add_argument('model'); a.add_argument('kv',nargs='*'); a.add_argument('--set',action='append',default=[],dest='sets')
a.add_argument('--sizes',default='300,2000,8000'); a.add_argument('--turns',type=int,default=1); a.add_argument('--reads',type=int,default=2); o=a.parse_args()
W='river stone lamp garden window copper morning letter bridge winter orange silver market forest candle harbour engine pencil mirror valley'.split()
def text(n,r):                                                          # about n tokens: lines of 12 words, near 17 tokens each
    k=max(8,n//17); codes={r.randrange(k):r.randrange(1000,9999) for _ in range(4)}; L=[]
    for i in range(k): L.append('Line %d: the secret code of the %s is %d.'%(i,W[i%len(W)],codes[i]) if i in codes else 'Line %d: '%i+' '.join(r.choice(W) for _ in range(12))+'.')
    q=sorted(codes)[:1]+sorted(codes)[-1:]
    return '\n'.join(L)+'\n\nWhich secret codes are written on line %d and on line %d? Reply with the two numbers only.'%(q[0],q[-1]),[str(codes[q[0]]),str(codes[q[-1]])]
def post(p,b):
    try: return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=3600)
    except urllib.error.HTTPError as e: raise SystemExit('%s: %s'%(p,e.read()[:500]))
S=[(x.partition('=')[0],dict(y.split('=',1) for y in x.partition('=')[2].split(',') if y)) for x in o.sets]; seen={}
for t in range(o.turns):
    for name,sw in (S if t%2==0 else S[::-1]):
        env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; env.update(sw); lp='%s/%s-%d.log'%(WORK,name,t+1); log=open(lp,'w')
        p=subprocess.Popen([o.exe,'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',WORK+'/settings.json','--models',MODELS,'--detailed-log'],cwd=WORK,env=env,stdout=log,stderr=log,creationflags=0x08000000)
        try:
            for _ in range(200):
                if p.poll() is not None: raise SystemExit('the server stopped: '+lp)
                try: urllib.request.urlopen(U+'/api/info',timeout=2); break
                except Exception: time.sleep(.3)
            b=dict(model=o.model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=False,dflash=False,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,threads=8,thinking=False)
            b.update({k:json.loads(v) for k,v in (x.split('=',1) for x in o.kv)}); t0=time.time(); post('/api/load',b).read(); print('%s, turn %d: loaded in %.0f s'%(name,t+1,time.time()-t0),flush=True)
            r=random.Random(7+t)
            for n in map(int,o.sizes.split(',')):
                for k in range(o.reads):
                    q,want=text(n,r); d=None; s=''
                    for l in post('/api/chat',{'messages':[{'role':'user','content':q}],'temperature':0,'max_tokens':150,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True}):
                        if not l.startswith(b'data: {'): continue
                        j=json.loads(l[6:]); s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
                        if j.get('type')=='done': d=j
                        if j.get('type')=='error': print('   ERROR',str(j)[:300])
                    if not d: print('   no end'); continue
                    pn=d.get('n_prompt') or d.get('prompt_tokens') or 0; ps=d.get('prompt_s') or 0; tps=d.get('prompt_tps') or (pn/ps if ps else 0); ok=all(w in s for w in want)
                    print('   %6d tokens %8.0f tok/s  %s%s'%(pn,tps,'right' if ok else 'WRONG: '+ascii(s[:300])+' wanted '+' '.join(want),'  (first)' if k==0 else ''),flush=True)
                    if not pn: print('   ',{x:y for x,y in d.items() if not isinstance(y,(list,dict))})
                    if k: seen.setdefault((n,name),[]).append(tps)
        finally: p.terminate(); p.wait(); log.close()
        for l in open(lp,encoding='utf-8',errors='replace'):
            if 'engine:' in l or 'ggml\'s graph' in l: print('      '+l.strip()[:200])
print('\ntok/s after the first, every run in brackets')
for (n,name),v in sorted(seen.items()): print('  %6d %-8s %8.0f  (%s)'%(n,name,sum(v)/len(v),' '.join('%.0f'%x for x in v)))
