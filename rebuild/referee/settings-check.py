# settings-check.py [NAME ...]: every setting of the panel, one load each: does the new engine do the work, and is the text right?
# (Qwen4 UD-IQ3_XXS, 32K, the test server of nemochonk/nc.py already started on port 8043.) A row: NEW when no step went to the old engine
# (by the server's log), the answers of two turns checked (a sum and a word from a longer text). Uses the graphics card.
import json,os,re,sys,time,urllib.request,urllib.error
U='http://127.0.0.1:8043'; LOG=os.environ.get('NC_WORK','C:/dev/referee/qwen4-data/work-set')+'/server.log'
M=os.environ.get('MODEL','unsloth/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf')
B=dict(model=M,device='CUDA0',ctx=32768,kv_type='f16',batch=1024,flash_attn=True,speculative=True,dflash=True,draft_max=4,lookup=-1,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,engine=True,engine_v2=True,engine_v2_drafter=True,engine_v2_accept=False,threads=16,cpu_cores='all',thinking=False,connections=1,multi_gpu=True,seed=-1,ram_keep_mb=0,vram_limit_mb=0,experts_used=0,temperature=0.7,top_k=20,top_p=.95,min_p=.05,repeat_penalty=1,presence_penalty=0)
C={'as usual':{},'KV q8_0':dict(kv_type='q8_0'),'KV q5_0':dict(kv_type='q5_0'),'KV q4_0':dict(kv_type='q4_0'),'KV f32':dict(kv_type='f32'),
'batch 256':dict(batch=256),'batch 4096':dict(batch=4096),'threads 4':dict(threads=4),'fast cores':dict(cpu_cores='fast'),'flash attention off':dict(flash_attn=False),
'experts used 4':dict(experts_used=4),'VRAM limit 14 GB':dict(vram_limit_mb=13350),'VRAM limit 14 GB, KV q8_0':dict(vram_limit_mb=13350,kv_type='q8_0'),'VRAM limit 9 GB':dict(vram_limit_mb=8580),'RAM to keep 20 GB':dict(ram_keep_mb=19070),
'split by layers, 14 GB':dict(split_mode='layers',vram_limit_mb=13350),'split by experts, 14 GB':dict(split_mode='experts',vram_limit_mb=13350),'busiest experts off, 14 GB':dict(hot_experts=False,live_experts=False,vram_limit_mb=13350),
'follow the chat off, 14 GB':dict(live_experts=False,vram_limit_mb=13350),'mailbox off, 14 GB':dict(mailbox=False,vram_limit_mb=13350),'lend VRAM off, 14 GB':dict(lend_vram=False,vram_limit_mb=13350),'SSD off, 14 GB':dict(ssd=False,vram_limit_mb=13350),
'guesser on the old way':dict(engine_v2_drafter=False),'greedy checks on the card':dict(engine_v2_accept=True,temperature=0),'MTP block, not DFlash':dict(dflash=False),'no guessing':dict(speculative=False,dflash=False,lookup=0),'lookup 0':dict(lookup=0),'lookup 8':dict(lookup=8),'1 guess':dict(draft_max=1),'8 guesses':dict(draft_max=8),
'2 connections':dict(connections=2),'context split on, 14 GB':dict(context_split='on',vram_limit_mb=13350),'thinking':dict(thinking=True),'temperature 0':dict(temperature=0),'repeat penalty 1.2':dict(repeat_penalty=1.2),'presence penalty 1.5':dict(presence_penalty=1.5),'top-k 0':dict(top_k=0),'top-k 2000':dict(top_k=2000),'top-p 1, min-p 0':dict(top_p=1,min_p=0),'seed 7':dict(seed=7),'processor only':dict(device='cpu',force_cpu=True)}
LONG='The harbour master kept a list. '+' '.join('On day %d the boat %s brought %d crates of %s.'%(i,n,7*i+3,g) for i,(n,g) in enumerate([('Tern','lemons'),('Gull','salt'),('Heron','rope'),('Plover','tea'),('Curlew','candles'),('Dunlin','nails'),('Petrel','cork'),('Fulmar','slate'),('Avocet','honey'),('Skua','wool'),('Eider','brass'),('Knot','pepper'),('Teal','glass'),('Smew','barley')]*2,1))
def post(p,b,t=900): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def chat(ms,b,n):
    q=dict(messages=ms,max_tokens=n,workspace=False,merge_tokens=True,**{k:b[k] for k in ('temperature','top_k','top_p','min_p','repeat_penalty','presence_penalty')}); T='';d={}
    for l in post('/api/chat',q):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]); T+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
            if j.get('type')=='error': T+=' ERROR '+str(j)[:150]
    return T,d
for name in sys.argv[1:] or list(C):
    b=dict(B,**C[name]); at=os.path.getsize(LOG); t0=time.time()
    try:
        post('/api/load',b).read(); ls=time.time()-t0; n=1500 if b['thinking'] else 250
        q1='What is 17 + 25? Then write two short sentences about the sea.'; a1,d1=chat([{'role':'user','content':q1}],b,n)
        a2,d2=chat([{'role':'user','content':q1},{'role':'assistant','content':a1.split('</think>')[-1].strip()},{'role':'user','content':LONG+' Which goods did the boat Avocet bring first, and how many crates? Answer in one sentence.'}],b,n)
        ok=('42' in a1)+('honey' in a2.lower() and '66' in a2); err=''
    except urllib.error.HTTPError as e: ls=time.time()-t0; ok=-1; err='HTTP %d %s'%(e.code,e.read()[:160].decode(errors='replace'))
    except Exception as e: ls=time.time()-t0; ok=-1; err=repr(e)[:160]
    log=open(LOG,encoding='utf-8',errors='replace').read()[at if at<os.path.getsize(LOG) else 0:]
    old=sorted(set(re.findall(r'engine: (not used[^\n]*|a step went[^\n]*|a prompt went[^\n]*|a reply.s words[^\n]*|the [A-Za-z ]*stays[^\n]*)',log))); new='replies run the ggml-free' in log
    print('%-28s %-9s answers %s | load %3.0f s | %s'%(name,'NEW' if new and not [x for x in old if 'words are picked' not in x and 'image' not in x] else 'mixed' if new else 'OLD','%d of 2'%ok if ok>=0 else 'FAILED',ls,err or '%.0f tok/s'%d2.get('gen_tps',0)),flush=True)
    for x in old: print('      '+x[:170])
    if 0<=ok<2: print('      1: %r\n      2: %r'%(a1[-160:],a2[-200:]))
