# settings-panel.py EXE WORK MODEL_SET [NAME ...]: every setting of the panel on our engine, on the 5080 PC (uses the graphics card).
# Starts its own server (port 8049, settings of its own in WORK). A load a case; the chat's sampling settings share one load.
# A row: did it load, were two known answers right, tok/s, and what /api/info says differently from the usual setup (a setting that does nothing shows there).
# TIERLM_TEST_FAST_CPUS=0,2,4,6 makes "fast cores" real on a processor whose cores are all alike.
# MODEL_SET: moe (Qwen4 UD-Q4_K_M with DFlash and MTP, bigger than the card) or dense (Qwen3.8-9B with MTP, all on the card). OUT: WORK/rows.jsonl
import json,os,re,subprocess,sys,time,urllib.request,urllib.error
exe,W,SET=sys.argv[1:4]; R=os.path.abspath(os.path.dirname(__file__)+'/../..'); U='http://127.0.0.1:8049'; os.makedirs(W,exist_ok=True)
ROOT=os.environ.get('MODELS','C:/tierlm/models')
MOE='unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'; DENSE='empero-ai/Qwen3.8-9B-Distill-GGUF/Qwen3.8-9B-Q8_0.gguf'
moe=SET=='moe'
# the page's own request (web/index.html, loadBody), the usual setup
B=dict(model=MOE if moe else DENSE,device='CUDA0',ctx=int(os.environ.get('CTX',131072)),threads=8,flash_attn=True,kv_type='f16',batch=0,cpu_cores='all',speculative=True,draft_max=4 if moe else 3,dflash=moe,lookup=-1,experts_used=0,seed=-1,force_cpu=False,
  vram_limit_mb=0,ram_keep_mb=0,split_mode='auto',settings_v=2,multi_gpu=True,connections=1,min_tps=5,hot_experts=moe,live_experts=moe,mailbox=True,lend_vram=True,bf16_q8=True,thinking=False,
  temperature=.7,top_k=20,top_p=.95,min_p=.05,repeat_penalty=1,presence_penalty=0)
S=('temperature','top_k','top_p','min_p','repeat_penalty','presence_penalty')
C={'as usual':{},'KV q8_0':dict(kv_type='q8_0'),'KV q5_0':dict(kv_type='q5_0'),'KV q4_0':dict(kv_type='q4_0'),'KV f32':dict(kv_type='f32'),'context 32K':dict(ctx=32768),
 'batch 256':dict(batch=256),'batch 1024':dict(batch=1024),'batch 4096':dict(batch=4096),'threads 4':dict(threads=4),'threads 2':dict(threads=2),'threads 16':dict(threads=16),'fast cores':dict(cpu_cores='fast'),'flash attention off':dict(flash_attn=False),
 'VRAM limit 12 GB':dict(vram_limit_mb=11444),'VRAM limit 9 GB':dict(vram_limit_mb=8583),'RAM to keep 10 GB':dict(ram_keep_mb=9537),
 'split by layers':dict(split_mode='layers',vram_limit_mb=11444),'split by experts':dict(split_mode='experts',vram_limit_mb=11444),'mailbox off':dict(mailbox=False),'lend VRAM off':dict(lend_vram=False),
 'BF16 kept':dict(bf16_q8=False),'SSD off':dict(ssd=False),'no guessing':dict(speculative=False,dflash=False,lookup=0),'prompt lookup only':dict(speculative=False,dflash=False,lookup=8),'lookup off':dict(lookup=0),'lookup 16':dict(lookup=16),
 '1 guess':dict(draft_max=1),'8 guesses':dict(draft_max=8),'guess rule off':dict(draft_cost=False),'2 connections':dict(connections=2),'4 connections':dict(connections=4),'fixed seed':dict(seed=7),'thinking':dict(thinking=True),
 'one graphics card':dict(multi_gpu=False),'device auto':dict(device='auto')}
if moe: C.update({'MTP block, not DFlash':dict(dflash=False),'experts used 4':dict(experts_used=4),'busiest off':dict(hot_experts=False,live_experts=False),'busiest only, no following':dict(live_experts=False)})
else: C.update({'context split on':dict(context_split='on',vram_limit_mb=11444),'context split off':dict(context_split='off',vram_limit_mb=11444),'9 GB, context split off':dict(vram_limit_mb=8583,context_split='off'),
 '9 GB, split off, 2 threads':dict(vram_limit_mb=8583,context_split='off',threads=2),'9 GB, split off, fast cores':dict(vram_limit_mb=8583,context_split='off',threads=4,cpu_cores='fast')})
CHAT={'temperature 0':dict(temperature=0),'temperature 1.5':dict(temperature=1.5,top_k=20),'repeat penalty 1.1':dict(repeat_penalty=1.1),'presence penalty 1.0':dict(presence_penalty=1.0),'top-k 0':dict(top_k=0),'top-k 2000':dict(top_k=2000),'top-p 1, min-p 0':dict(top_p=1,min_p=0),'top-p 0.5':dict(top_p=.5),'min-p 0.3':dict(min_p=.3)}
LONG='The harbour master kept a list. '+' '.join('On day %d the boat %s brought %d crates of %s.'%(i,n,7*i+3,g) for i,(n,g) in enumerate([('Tern','lemons'),('Gull','salt'),('Heron','rope'),('Plover','tea'),('Curlew','candles'),('Dunlin','nails'),('Petrel','cork'),('Fulmar','slate'),('Avocet','honey'),('Skua','wool'),('Eider','brass'),('Knot','pepper'),('Teal','glass'),('Smew','barley')]*2,1))
Q1='What is 17 + 25? Then write a Python function that returns the n-th prime number, with a docstring.'; Q2=LONG+' Which goods did the boat Avocet bring first, and how many crates? Answer in one sentence.'
def req(p,b=None,t=280):
    r=urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}); return urllib.request.urlopen(r,timeout=t)
def chat(ms,b,n):
    q=dict(messages=ms,max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,**{k:b[k] for k in S}); T='';d={}
    for l in req('/api/chat',q):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]); T+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
            if j.get('type')=='error': T+=' ERROR '+str(j)[:200]
    return T,d
def flat(j,p=''):
    o={}
    for k,v in j.items():
        if isinstance(v,dict): o.update(flat(v,p+k+'.'))
        elif not isinstance(v,list): o[p+k]=v
    return o
log=open(W+'/server.log','a',encoding='utf-8',errors='replace'); at0=log.tell()
srv=subprocess.Popen([exe,'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',W+'/settings.json','--models',ROOT,'--detailed-log'],cwd=W,stdout=log,stderr=log,creationflags=0x08000000)
def tail(at): 
    f=open(W+'/server.log',encoding='utf-8',errors='replace'); f.seek(at); return f.read()
usual=json.load(open(W+'/usual.json')) if os.path.exists(W+'/usual.json') else None
SKIP=re.compile(r'load_s|_ms|uptime|time|tps|picks|hits|busy|waiting|free|used_mb|commit|link|progress|seen|bytes_read|total_')
def row(name,b,two=True):
    global usual
    at=os.path.getsize(W+'/server.log'); n=1500 if b['thinking'] else 300; a1,d1=chat([{'role':'user','content':Q1}],b,n)
    a2,d2=chat([{'role':'user','content':Q1},{'role':'assistant','content':a1.split('</think>')[-1].strip()},{'role':'user','content':Q2}],b,n)
    good=('42' in a1)+('honey' in a2.lower() and '66' in a2); i=flat(json.loads(req('/api/info').read())); i={k:v for k,v in i.items() if not SKIP.search(k)}
    if name=='as usual': usual=i; json.dump(i,open(W+'/usual.json','w'))
    diff={k:(usual.get(k),v) for k,v in i.items() if usual and usual.get(k)!=v} if usual else {}
    said=[re.sub(r'^[\d: ]+','',x)[:170] for x in sorted(set(re.findall(r"[^\n]*(?:isn't|not used|can't|refus|failed|too small|went to|ERROR|error)[^\n]*",tail(at))))][:4]
    return good,d1,d2,a1,a2,diff,said
def show(name,r,ls):
    good,d1,d2,a1,a2,diff,said=r
    print('%-28s right %d of 2 | load %3.0f s | %5.1f tok/s%s'%(name,good,ls,d1.get('gen_tps',0),' | '+', '.join('%s %s>%s'%(k,str(a)[:24],str(v)[:24]) for k,(a,v) in list(diff.items())[:9]) if diff else ''),flush=True)
    for x in said: print('      log: '+x)
    if good<2: print('      1: %r\n      2: %r'%(a1[:200],a2[-300:]))
    json.dump(dict(name=name,good=good,tps=d1.get('gen_tps'),d1=d1,a1=a1,a2=a2,diff=diff,said=said,load=ls),open(W+'/rows.jsonl','a')); open(W+'/rows.jsonl','a').write('\n')
try:
    for _ in range(150):
        try: req('/api/info',t=2); break
        except Exception: time.sleep(.2)
    for name in sys.argv[4:] or list(C)+['chat']:
        ch=name=='chat'; b=dict(B,**({} if ch else C[name])); t0=time.time(); at=os.path.getsize(W+'/server.log')
        try:
            req('/api/load',b).read(); ls=time.time()-t0
            for nm,c in (CHAT.items() if ch else [(name,{})]): show(nm,row(nm,dict(b,**c)),ls)
        except urllib.error.HTTPError as e: print('%-28s FAILED HTTP %d %s'%(name,e.code,e.read()[:300].decode(errors='replace')),flush=True)
        except Exception as e:
            print('%-28s FAILED %r'%(name,e),flush=True); print(tail(at)[-600:])
            if srv.poll() is not None: print('server gone, code',srv.returncode); break
finally: srv.terminate(); srv.wait()
