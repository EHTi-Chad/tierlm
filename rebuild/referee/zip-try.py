# zip-try.py ZIP MODEL [key=json ...]: unpacks a preview zip into a new folder, starts its program as its start file does (port 8077, no switches, the models folder given), checks the page,
# loads MODEL and prints three replies: code, an essay, a question about a long text (the answer is known). Uses the graphics card.
import json,os,random,re,subprocess,sys,tempfile,time,urllib.request as R,zipfile
z,model,kv=sys.argv[1],sys.argv[2],sys.argv[3:]; d=tempfile.mkdtemp(prefix='zip-try-',dir='C:/dev/referee'); zipfile.ZipFile(z).extractall(d); print('unpacked in',d); U='http://127.0.0.1:8077'
print('switches in the start file:',re.findall(r'(?m)^set "(TIERLM_\w+=\w+)"',open(d+'/start-tierlm-preview.bat').read()))
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_') and 'CUDA' not in k.upper()}; env['PATH']='C:/Windows/System32;C:/Windows'; env['TIERLM_LEND_LOG']='1'; os.makedirs(d+'/logs',exist_ok=True)
p=subprocess.Popen([d+'/tierlm-server.exe','--web','web','--port','8077','--detailed-log','--log-file','logs/preview.txt','--models',os.environ.get('MODELS','C:/tierlm/models')],cwd=d,env=env,stdout=open(d+'/out.txt','w'),stderr=subprocess.STDOUT,creationflags=0x08000000)
def post(a,b):
    try: return R.urlopen(R.Request(U+a,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=900)
    except R.HTTPError as e: sys.exit('%s: %s'%(a,e.read()[:400]))
try:
    for _ in range(200):
        if p.poll() is not None: sys.exit('it stopped: '+open(d+'/out.txt').read()[-800:])
        try: print('page bytes',len(R.urlopen(U+'/',timeout=2).read())); break
        except OSError: time.sleep(.3)
    b=dict(model=model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=True,dflash=True,lookup=0,split_mode='auto',hot_experts=True,live_experts=True,lend_vram=True,mailbox=True,bf16_q8=True,threads=8,thinking=False); b.update({k:json.loads(v) for k,v in (x.split('=',1) for x in kv)})
    t=time.time(); post('/api/load',b).read(); print('loaded in %.0f s'%(time.time()-t),flush=True)
    r=random.Random(3); W='river stone lamp garden window copper morning letter bridge winter'.split(); L=['Line %d: '%i+' '.join(r.choice(W) for _ in range(12))+'.' for i in range(300)]; L[41]='Line 41: the secret code is 7316.'
    for q,n in (('Write a Python class for a bank account with deposit, withdraw and a transaction history. Then show how to use it.',700),('Write an essay of about 400 words about whales.',600),('\n'.join(L)+'\n\nWhat is the secret code? Reply with the number only.',40)):
        s='';e={}
        for l in post('/api/chat',{'messages':[{'role':'user','content':q}],'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'merge_tokens':True}):
            if not l.startswith(b'data: {'): continue
            j=json.loads(l[6:]); s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type')=='done': e=j
            if j.get('type')=='error': print('ERROR',j)
        print('\n--- prompt %s tokens in %.2f s; %s tokens, %.1f tok/s\n%s'%(e.get('n_prompt'),e.get('prompt_s') or 0,e.get('n_gen'),e.get('gen_tps') or 0,ascii(s).replace('\\n','\n')),flush=True)
finally: p.terminate(); p.wait()
print('\n=== log'); print('\n'.join(l[:200] for l in open(d+'/out.txt',errors='replace') .read().splitlines() if re.search('engine:|RAM pool:|error|failed|version|VRAM:',l)))
