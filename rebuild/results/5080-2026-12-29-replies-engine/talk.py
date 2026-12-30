# talk.py TAG STARTS CHATS TURNS N [K=V ...]: sampled chats of several turns, DFlash 4 (up to 7), prompt lookup on, the chat page's kind of settings; a hidden code asked for
# in each chat's last turn. Says what stopped, if anything did, and saves every reply to be read. Qwen4 NVFP4, 128K, f16. Port 8061, its own folder.
import json,os,subprocess,sys,time,urllib.request,random
U='http://127.0.0.1:8061'; W=os.environ.get('TALK_WORK','C:/dev/referee/replies-eng/talk'); os.makedirs(W,exist_ok=True)
tag,starts,chats,turns,n=sys.argv[1],*map(int,sys.argv[2:6]); env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; env.update(x.split('=',1) for x in sys.argv[6:])
EXE=os.environ.get('EXE','C:/dev/tierlm-rebuild/build-dev/tierlm-server.exe'); M=os.environ.get('MODEL','C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf')
TEMP=float(os.environ.get('TEMP_','0.7'))
Q=['Write a complete Python command line todo app with argparse, a JSON file store, due dates, priorities and search. Write out all the code in full.','Now add unit tests for every command, in full.','Write a 700 word essay about how whales sleep.',
   'Write a C++ class called Human with 20 properties, all getters and setters, and comments.','Tell a long story about a lighthouse keeper who finds a door in the sea.','Write a single HTML file with a canvas snake game, all code in full.','Explain how a refrigerator works, step by step, for a curious ten year old.','Rewrite your last answer in a shorter form, then list its five main points.']
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900)
bad=0
for s in range(starts):
    lp='%s/%s-%d.log'%(W,tag,s); log=open(lp,'w')
    p=subprocess.Popen([EXE,'--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8061','--settings',W+'/settings.json','--models',os.environ.get('MODELS','C:/tierlm/models'),'--detailed-log'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(200):
            try: urllib.request.urlopen(U+'/api/info',timeout=2); break
            except Exception: time.sleep(.3)
        post('/api/load',dict(model=M,device='auto',ctx=int(os.environ.get('CTX','131072')),kv_type='f16',batch=0,flash_attn=True,speculative=True,dflash=True,draft_max=4,lookup=int(os.environ.get('LOOKUP','6')),split_mode='auto',hot_experts=not os.environ.get('WHOLE'),live_experts=not os.environ.get('WHOLE'),lend_vram=True,mailbox=True,bf16_q8=True,threads=8,thinking=False,vram_limit_mb=int(os.environ.get('VRAM','14500')))).read()
        for c in range(chats):
            r=random.Random(1000*s+c); code='%d-%s'%(r.randint(10000,99999),r.choice(['heron','walnut','copper','violet'])); msgs=[]
            for t in range(turns+1):
                q=Q[(s*3+c*2+t)%len(Q)]
                if t==0: q='Remember this code for later: %s.\n\n'%code+q
                if t==turns: q='What was the code I asked you to remember? Reply with the code only.'
                msgs.append({'role':'user','content':q}); txt='';last=None
                for l in post('/api/chat',{'messages':msgs,'temperature':TEMP,'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'top_p':.95,'top_k':20,'min_p':.05,'repeat_penalty':1,'presence_penalty':0,'merge_tokens':True}):
                    if not l.startswith(b'data: {'): continue
                    j=json.loads(l[6:]); txt+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
                    if j.get('type')=='done': last=j
                    if j.get('type')=='error': print('   ERROR',str(j)[:300],flush=True); bad+=1
                msgs.append({'role':'assistant','content':txt}); open('%s/%s-%d-%d-%d.txt'%(W,tag,s,c,t),'w',encoding='utf-8').write(txt)
                sp=(last or {}).get('spec') or {}
                if t==turns: ok=code in txt; bad+=not ok; print('  start %d chat %d: code %s'%(s,c,'right' if ok else 'WRONG: %r wanted %s'%(txt[:80],code)),flush=True)
                elif last: print('  start %d chat %d turn %d: %5d tok %6.1f tok/s, spec %s'%(s,c,t,last['n_gen'],last['gen_tps'],{k:sp.get(k) for k in ('checks','drafted','accepted')}),flush=True)
                else: print('  start %d chat %d turn %d: NO END'%(s,c,t),flush=True); bad+=1
    except Exception as x: print('  start %d: STOPPED: %s (server exit code %s)'%(s,str(x)[:200],p.poll()),flush=True); bad+=1
    finally:
        if p.poll() is not None: print('  the server had stopped by itself, code',p.poll()); bad+=1
        p.terminate(); p.wait(); log.close()
print(tag,'faults:',bad)
