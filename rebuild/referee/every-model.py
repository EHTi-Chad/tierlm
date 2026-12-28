# every-model.py WORK EXE [NAME ...]: every model on G:\Models through the real server, one at a time (uses the graphics card; the 5090 PC).
# 128K context (or the model's own limit), 16-bit, thinking off, guessing with what the model brings. Each: load, 4 questions with known answers, two replies of 800 tokens
# (code, essay; sampling on), a code hidden in a text of about 9,000 and one of about 30,000 tokens, a third reply after them. One start a model, so its speeds are a sample, not a result.
# OUT: WORK/<name>/ (replies, the server's log) and WORK/every.jsonl. A name can carry settings: NAME:key=json,key=json
import json,os,re,subprocess,sys,time,urllib.request,urllib.error
W,EXE=sys.argv[1:3];R=os.path.abspath(os.path.dirname(os.path.abspath(__file__))+'/../..').replace('\\','/');G='G:/Models';U='http://127.0.0.1:8049';os.makedirs(W,exist_ok=True)
S,Q='SenseNova/SenseNova-Loop-9B/SenseNova-Loop-9B-','unsloth/Qwen4-35B-A3B/'
# file, guesses (0: none; the drafter or MTP block beside the model), VRAM experts follow the reply
M={'v4':('unsloth/DeepSeek-V4-Flash/UD-IQ3_XXS/DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf',0,1),
'super':('nvidia/Nemotron-3.5-Super-VL-120B-A12B/Q4_K_M/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_K_M-00001-of-00002.gguf',2,1),
'bolt':('nvidia/Nemotron-3.5-Bolt-74B-A9B-24GB/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf',0,0),
'nemochonk':('unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf',2,1),
'flash-q4':('unsloth/Qwen3.8-Flash-Next/Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf',2,1),
'flash-iq3':('unsloth/Qwen3.8-Flash-Next/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf',2,1),
'oss120':('openai/gpt-oss-120b/MXFP4/gpt-oss-120b-MXFP4-00001-of-00002.gguf',0,1),'oss20':('openai/gpt-oss-20b/gpt-oss-20b-MXFP4.gguf',0,0),'oss20-b':('bartowski/gpt-oss-20b/openai_gpt-oss-20b-MXFP4.gguf',0,0),
'gemma4-26':('unsloth/Gemma-4-26B-A4B-it/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf',0,0),'gemma4-e4b':('unsloth/Gemma-4-E4B-it/gemma-4-E4B-it-Q4_K_M.gguf',0,0),'gemma3-12':('unsloth/Gemma-3-12b-it/gemma-3-12b-it-Q4_K_M.gguf',0,0),
'inkling2':('unsloth/Inkling-2-Mini/Inkling-2-Mini-UD-Q8_K_XL.gguf',0,0),'sn-q8':(S+'Q8_0.gguf',3,0),'sn-bf16':(S+'BF16.gguf',3,0),
'nvfp4':('nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf',4,0),'q4-iq3':(Q+'UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf',4,0),'q4-xl':(Q+'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',4,0),
'q8-xl':(Q+'UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf',4,1),'q4-gsq':('ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf',4,0),
'qwen36':('Qwen/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q4_K_M.gguf',0,0),'q38-q3':('unsloth/Qwen3.8-27B/Qwen3.8-27B-Q3_K_S.gguf',3,0),'q38-q6':('unsloth/Qwen3.8-27B/Qwen3.8-27B-Q6_K.gguf',3,0),'q38-q8':('unsloth/Qwen3.8-27B/Qwen3.8-27B-UD-Q8_K_L.gguf',3,0),
'moonlight':('mmnga/Moonlight-16B-A3B-Instruct/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf',0,0),'coder14':('Qwen/Qwen2.5-Coder-14B-Instruct/Qwen2.5-Coder-14B-Instruct-Q6_K.gguf',0,0),'qwen25vl':('Qwen/Qwen2.5-VL-7B-Instruct/Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf',0,0)}
ASK=[('What is 17 times 23? Answer with the number only.','391'),('Name the capital of Australia in one word.','Canberra'),('Which planet is the largest in the solar system? One word.','Jupiter'),
('Tom has 12 apples, gives away 5 and buys 9 more. How many has he now? Answer with the number only.','16')]
CODE='Write a complete C++ class for a bank account with deposits, withdrawals, interest and a history, with comments and tests.'
def text():
    d=open(R+'/docs/ARCHITECTURE.md',encoding='utf-8').read()+open(R+'/README.md',encoding='utf-8').read();return re.sub(r'\d{5,}','',d)
def post(p,b,t=900): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
def ask(q,n,**k):
    s='';d={};b=dict(messages=[dict(role='user',content=q)],max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True);b.update(k)
    for l in post('/api/chat',b):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'):d=j
    return s,d
def run(name):
    key,_,more=name.partition(':');f,g,live=M[key];w=W+'/'+re.sub(r'\W+','_',name);os.makedirs(w,exist_ok=True);log=open(w+'/log.txt','w',encoding='utf-8');r=dict(name=name);env=dict(os.environ)
    p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port','8049','--settings',w+'/settings.json','--models',G,'--detailed-log'],cwd=w,stdout=log,stderr=log,env=env,creationflags=0x08000000)
    try:
        for _ in range(150):
            try: urllib.request.urlopen(U+'/api/info',timeout=2);break
            except Exception: time.sleep(.2)
        b=dict(model=f,device='auto',ctx=131072,kv_type='f16',batch=0,speculative=g>0,draft_max=g,dflash=g>0,lookup=0,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=bool(live),thinking=False)
        b.update({k:json.loads(v) for k,v in(x.split('=',1) for x in more.split(',') if x)});t=time.time();post('/api/load',b).read();r['load']=round(time.time()-t)
        i=json.load(urllib.request.urlopen(U+'/api/info',timeout=9));r['ctx']=i.get('ctx')
        r['asked']=0;r['wrong']=[]
        for q,a in ASK:
            s,d=ask(q,500,temperature=0);ok=a.lower() in s.lower();r['asked']+=ok
            if not ok:r['wrong'].append([a,s[-160:],d.get('error')])
        def write(tag,q,seed):
            s,d=ask(q,800,temperature=1,top_k=20,top_p=.95,min_p=.05,seed=seed);open(w+'/%s.txt'%tag,'w',encoding='utf-8').write(s);r[tag]=round(d.get('gen_tps',0),1);r[tag+'_n']=d.get('n_gen')
            if d.get('error'):r['error']=d['error']
        write('code',CODE,1);write('essay','Write a long essay about whales, at least 1000 words.',2)
        T=text();c=r['ctx'] or 0
        for n,z in((36000,'48213'),(120000,'70926')):
            if n/3.2>c-1000:continue
            s,d=ask('Read this text.\n\n'+T[:n//3]+'\n\nRemember: the gate code is '+z+'.\n\n'+T[n//3:n]+'\n\nWhat is the gate code hidden in the text? Answer with the number only.',400,temperature=0)
            r['prompt%d'%(n//1000)]=[d.get('n_prompt'),round(d.get('n_prompt',0)/max(d.get('prompt_s') or 1e-9,1e-9)),z in s];
            if z not in s:r['wrong'].append([z,s[-160:],d.get('error')])
        write('after',CODE,3)
    except urllib.error.HTTPError as e:r['error']=e.read()[:400].decode(errors='replace')
    except Exception as e:r['error']=repr(e)
    finally:p.terminate();p.wait();log.close()
    L=open(w+'/log.txt',encoding='utf-8',errors='replace').read();r['where']=[x[:260] for x in (re.sub(r'^\d\d:\d\d:\d\d\s+','',y) for y in L.splitlines()) if re.match(r'loaded|SSD tier|RAM pool:|engine: replies run|engine: a prompt isn|context memory:|engine: the .* can',x.strip())][-7:]
    open(W+'/every.jsonl','a',encoding='utf-8').write(json.dumps(r)+'\n');x=dict(r);x.pop('where');print(json.dumps(x),flush=True);time.sleep(2)
for n in sys.argv[3:] or list(M):run(n)
