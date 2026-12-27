# speed-pair.py WORK OLD_EXE NEW_EXE [NAME ...]: two builds of the server, model by model in turns (old, new, new, old), on the 5080 PC (uses the graphics card).
# 128K context (or the model's own limit), 16-bit, temperature 0, the usual settings (guessing where the model brings a drafter), 400 tokens of code, of an essay, of code; and a prompt of about 6,000 tokens.
# Prints each start's tok/s and whether the two builds wrote the same text. OUT: WORK/pair.jsonl
import json,os,subprocess,sys,time,urllib.request,urllib.error
W,OLD,NEW=sys.argv[1:4]; R=os.path.abspath(os.path.dirname(__file__)+'/../..'); os.makedirs(W,exist_ok=True); U='http://127.0.0.1:8049'
T='C:/tierlm/models';D='C:/dev/models'
M={'llama3b':(D,'Llama-3.2-3B-Instruct-Q8_0.gguf',0),'qwen25':(D,'qwen2.5-3b-instruct-q8_0.gguf',0),'qwen3-4b':(D,'Qwen3-4B-Q8_0.gguf',0),'gemma4b':(D,'gemma-3-4b-it-Q8_0.gguf',0),'gemma27b':(D,'gemma-3-27b-it-Q4_K_M.gguf',0),
 'olmoe':(D,'OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf',0),'qwen3-30b':(D,'Qwen3-30B-A3B-Q4_K_M.gguf',0),'glm':(D,'GLM-4.7-Flash-Q4_K_M.gguf',0),'coder':(D,'Qwen3-Coder-Next-Q4_K_M.gguf',0),
 'qwen38':(T,'empero-ai/Qwen3.8-9B-Distill-GGUF/Qwen3.8-9B-Q8_0.gguf',3),'qwen4':(T,'unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf',4)}
def add(name,pat,k):
    for r,_,fs in os.walk(T):
        for f in sorted(fs):
            if pat(r.replace('\\','/'),f) and 'mmproj' not in f.lower() and 'mtp' not in f.lower() and 'dflash' not in (r+f).lower(): M[name]=(T,os.path.relpath(r+'/'+f,T).replace('\\','/'),k); return
add('nvfp4',lambda r,f:'NVFP4' in r and f.endswith('.gguf'),4); add('qwen36',lambda r,f:'Qwen3.6-35B' in r and f.endswith('.gguf'),0); add('nemochonk',lambda r,f:'NemoChonk' in r and f.endswith('.gguf'),0)
Q=['Write a C++ class for a bank account with deposits, withdrawals, interest and a history, with comments.','Write an essay about how lighthouses changed coastal trade.','Write a Python module that parses CSV files by hand, with quotes and escapes, and tests for it.']
LONG=' '.join('On day %d the keeper wrote that %d boats passed, the wind was %s and the lamp burned %d litres.'%(i,i*7%23,['north','east','south','west'][i%4],i*3%11) for i in range(1,215))+' In one sentence: what was the wind on day 101?'
def req(p,b=None,t=290): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def chat(q,n):
    X='';d={}
    for l in req('/api/chat',dict(messages=[dict(role='user',content=q)],max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0,top_k=20,top_p=.95,min_p=.05,repeat_penalty=1,presence_penalty=0)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]); X+=''.join(j.get('texts',[]))+(j.get('text','') if j.get('type')=='token' else ''); d=j if j.get('type')=='done' else d
    return X,d
def start(tag,exe,name):
    root,f,g=M[name]; log=open(W+'/%s.log'%tag,'a',encoding='utf-8'); web=R+'/web' if tag=='new' else os.path.dirname(exe)+'/web'
    s=subprocess.Popen([exe,'--web',web if os.path.isdir(web) else R+'/web','--host','127.0.0.1','--port','8049','--settings',W+'/%s.json'%tag,'--models',root,'--detailed-log'],cwd=W,stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(150):
            try: req('/api/info',t=2); break
            except Exception: time.sleep(.2)
        t0=time.time()
        req('/api/load',dict(model=f,device='auto',ctx=131072 if name!='olmoe' else 4096,kv_type='f16',batch=0,speculative=g>0,draft_max=g or 3,dflash=g==4,lookup=-1 if g else 0,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=False,thinking=False)).read()
        t=time.time()-t0; o=[chat(q,400) for q in Q]; x,d=chat(LONG,30) if name!='olmoe' else ('',{})
        return dict(load=t,tps=[round(a[1].get('gen_tps',0),1) for a in o],text=[a[0] for a in o],prompt=d,ans=x)
    except urllib.error.HTTPError as e: return dict(err=e.read()[:200].decode(errors='replace'))
    except Exception as e: return dict(err=repr(e))
    finally: s.terminate(); s.wait(); time.sleep(1)
for name in sys.argv[4:] or list(M):
    r={'old':[],'new':[]}
    for tag in os.environ.get('ORDER','old new new old').split(): r[tag].append(start(tag,OLD if tag=='old' else NEW,name))
    for tag,v in r.items():
        for a in v: print('%-10s %s %s'%(name,tag,a.get('err') or '%s tok/s | prompt %s tok/s | load %.0f s | %s'%(a['tps'],round(a['prompt'].get('n_prompt',0)/max(a['prompt'].get('prompt_s',1),1e-9)),a['load'],a['ans'][:70].replace('\n',' '))),flush=True)
    a,b=r['old'][0],r['new'][0]
    if 'text' in a and 'text' in b: print('%-10s same text: %s'%(name,[x==y for x,y in zip(a['text'],b['text'])]),flush=True)
    open(W+'/pair.jsonl','a').write(json.dumps(dict(name=name,**r))+'\n')
