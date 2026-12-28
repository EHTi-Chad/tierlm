# run.py EXE TAG FILE CTX KV JOBS [key=json | ENV=V ...]: one start of the server (port 8049, its own settings), then the jobs. Uses the graphics card.
#   FILE  nvfp4, q4 (UD-Q4_K_XL), iq3 (UD-IQ3_XXS)   JOBS, by commas: ask (short questions with known answers), needleN (a text of about N tokens with a hidden
#   code, asked for at the end), fillN (the same text, a summary of 60 tokens asked: prompt speed), cpp / essay (replies to the end, sampled; cppN: N at most)
# Settings as in Chad's chats: DFlash 2 with 4 guesses, lookup by itself, temperature 1, top-k 20, top-p .95, min-p .05, thinking off. No TIERLM_ switches but those named.
# One line a job goes to out.jsonl, the text to txt-TAG-JOB-n.txt, all in C:/dev/referee/n1227/out.
import json,os,re,subprocess,sys,time,urllib.request
W='C:/dev/referee/n1227/out';SRC='C:/dev/referee/n1227/src-0914';U='http://127.0.0.1:8049';os.makedirs(W,exist_ok=True)
EXE,TAG,FILE,CTX,KV,JOBS=sys.argv[1:7];A=[x.split('=',1) for x in sys.argv[7:]]
M={'nvfp4':'nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf','q4':'unsloth/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
 'iq3':'unsloth/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf'}[FILE]
CPP='Create a C++ class called human. It must have 20 properties and all of the required methods to make it a class. Please comment throughout it.'
ASK=[('What is 17 times 23? Answer with the number only.','391'),('What is the capital of Australia? One word.','Canberra'),('Spell the word "bridge" backwards. Only the result.','egdirb'),
 ('A train leaves at 14:35 and arrives at 17:10. How many minutes is the trip? Answer with the number only.','155'),('Translate "good morning" into French. Only the translation.','onjour')]
T=re.sub(r'\d{5,}','',''.join(open(SRC+'/'+f,encoding='utf-8').read() for f in('docs/ARCHITECTURE.md','README.md','docs/API.md','docs/FAQ.md','docs/GETTING_STARTED.md','docs/CONSOLE.md','docs/BUILD.md')))
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')};env.update(x for x in A if x[0].isupper());SET={k:json.loads(v) for k,v in A if not k.isupper()}
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800)
def ask(t,n,**k):
    s='';d={};b=dict(messages=[dict(role='user',content=t)],max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=1,top_k=20,top_p=.95,min_p=.05,repeat_penalty=1,presence_penalty=0);b.update(k)
    for l in post('/api/chat',b):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type') in('done','error'): d=j
    return s,d
def note(job,s,d,**x):
    sp=d.get('spec') or {};c=sp.get('checks') or d.get('n_gen') or 1
    r=dict(tag=TAG,file=FILE,ctx=CTX,kv=KV,job=job,n_prompt=d.get('n_prompt'),prompt_s=d.get('prompt_s'),prompt_tps=round((d.get('n_prompt') or 0)/max(d.get('prompt_s') or 1e-9,1e-9)),n_gen=d.get('n_gen'),tps=round(d.get('gen_tps') or 0,1),
      words_a_check=round((d.get('n_gen') or 0)/c,2),ms_a_check=round(1000*(d.get('gen_s') or 0)/c,2),kept='%s/%s'%(sp.get('accepted'),sp.get('drafted')),error=d.get('message') if d.get('type')=='error' else None,**x)
    open(W+'/out.jsonl','a').write(json.dumps(r)+'\n');print({k:v for k,v in r.items() if v is not None and k not in('file','ctx','kv')},flush=True)
log=open(W+'/log-'+TAG+'.txt','w')
p=subprocess.Popen([EXE,'--web',SRC+'/web','--host','127.0.0.1','--port','8049','--settings',W+'/settings-'+TAG+'.json','--models','G:/Models','--detailed-log'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(150):
        try: urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception: time.sleep(.2)
    t0=time.time()
    post('/api/load',dict(model=M,device='auto',ctx=int(CTX),kv_type=KV,batch=0,flash_attn=True,threads=16,speculative=True,dflash=True,draft_max=4,lookup=-1,split_mode='auto',settings_v=2,connections=1,hot_experts=False,live_experts=False,thinking=False)|SET).read()
    print('%s loaded in %.0f s'%(TAG,time.time()-t0),flush=True);nc={}
    for job in JOBS.split(','):
        nc[job]=i=nc.get(job,0)+1;m=re.match(r'([a-z]+)(\d*)$',job);k,n=m[1],int(m[2] or 0)
        if k=='ask':
            ok=[]
            for q,a in ASK:
                s,d=ask(q,60,temperature=0);ok.append(a.lower() in s.lower());print('  %s %r'%('right' if ok[-1] else 'WRONG',s[:70]))
            note(job,s,d,right='%d/%d'%(sum(ok),len(ok)));continue
        if k in('needle','fill'):
            t=T[(i-1)*3000:][:int(n*CH)] if (CH:=float(env.get('CHARS','3.72'))) else '';h=len(t)*2//5
            if k=='needle': s,d=ask('Read these notes.\n\n'+t[:h]+'\n\nRemember: the gate code is 48213.\n\n'+t[h:]+'\n\nWhat is the gate code in the notes? Answer with the number only.',40,temperature=0);note(job,s,d,right='48213' in s,said=s[:40])
            else: s,d=ask('Read these notes.\n\n'+t+'\n\nWhat are these notes about? Answer in one sentence.',60,temperature=0);note(job,s,d,said=s[:160])
        else:
            s,d=ask(CPP if k=='cpp' else 'Write a 1500 word essay about whales.',n or 16000);note(job,s,d,done=d.get('stop_reason') or d.get('finish_reason') or d.get('stop'))
        open(W+'/txt-%s-%s-%d.txt'%(TAG,job,i),'w',encoding='utf-8').write(s)
except Exception as e: print('ERROR',repr(e),e.read()[:500] if hasattr(e,'read') else '')
finally: p.terminate();p.wait();log.close()
