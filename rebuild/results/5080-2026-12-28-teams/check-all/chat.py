# (check-all's copy of check-mixers/chat.py: MODEL=path and DFLASH=0 for another model; the PC's least free RAM printed; VLIM=8000 holds the card to that many MB at load (vram_limit_mb); more log lines printed at the end)
# chat.py WORK EXE [KEY=VALUE env ...]: Qwen4 NVFP4 in the real server (as the builder's codes.py loads it: 128K, f16, DFlash 4, lookup 4,
# busiest experts in VRAM and following, thinking off, greedy), three things the builder did not run:
#   B  continued chats: a text with a hidden code, its answer, a second text with a second code in the same chat (both codes asked for),
#      then a short question after that reply, then a sentence about the second text (printed, to be read)
#   E  reply speed right after a prompt: 6 code replies of 400 tokens, each in a new chat after a prompt of about 1,000 tokens
#   C  a long prompt (60,000 tokens or more) with a hidden code, twice, then a short summary in the same chat (printed, to be read)
# Run it under lock.sh. PARTS=BEC (env) picks the parts. Prints one line a result and the log's lines about the prompt path.
import json,os,re,subprocess,sys,time,urllib.request
sys.stdout.reconfigure(encoding='utf-8',errors='replace')
W,EXE=sys.argv[1:3];R='C:/dev/tierlm-rebuild';PORT=os.environ.get('PORT','8051');U='http://127.0.0.1:'+PORT;os.makedirs(W,exist_ok=True)
PARTS=os.environ.get('PARTS','BEC')
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')};env.update(x.split('=',1) for x in sys.argv[3:])
def doc(*fs):return re.sub(r'\d{5,}','',''.join(open(R+f,encoding='utf-8').read() for f in fs))
T=doc('/docs/ARCHITECTURE.md','/README.md')
LONG=doc('/docs/ARCHITECTURE.md','/docs/GETTING_STARTED.md','/docs/FAQ.md','/docs/TOOLS.md','/docs/CONSOLE.md','/docs/API.md')
p=subprocess.Popen([EXE,'--web',R+'/web','--host','127.0.0.1','--port',PORT,'--settings',W+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=W,stdout=open(W+'/log.txt','w'),stderr=subprocess.STDOUT,env=env,creationflags=0x08000000)
def post(q,b):return urllib.request.urlopen(urllib.request.Request(U+q,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800)
def chat(msgs,n,t=0):
    s='';d={};pr={}
    for l in post('/api/chat',dict(messages=msgs,max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=t,top_p=.95,top_k=20,min_p=.05,repeat_penalty=1)):
        if l.startswith(b'data: {'):
            j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type')=='prompt' or 'prompt_tps' in j:pr={k:j.get(k) for k in('n_prompt','n_new','reused','prompt_tps')}
            if j.get('type') in('done','error'):d=dict(j)
    if d.get('type')!='done':print('  NOT DONE:',json.dumps(d)[:300],flush=True)
    return s,d,pr
def pt(pr):return 'prompt %s tokens (%s new, %s reused) at %.0f tok/s'%(pr.get('n_prompt'),pr.get('n_new'),pr.get('reused'),pr.get('prompt_tps') or 0)
def U_(x):return dict(role='user',content=x)
def A_(x):return dict(role='assistant',content=x)
def hide(x,what,z):return x[:len(x)//3]+'\n\nRemember: the '+what+' code is '+z+'.\n\n'+x[len(x)//3:]
tag=os.path.basename(W)
import ctypes,threading as _th
class MS(ctypes.Structure):_fields_=[('len',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in('tp','ap','tpf','apf','tv','av','aev')]
def _free():
    m=MS();m.len=ctypes.sizeof(MS);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.ap>>20
RAM=[_free(),_free()]
def _watch():
    while True:RAM[1]=min(RAM[1],_free());time.sleep(.5)
_th.Thread(target=_watch,daemon=True).start()
try:
    for _ in range(150):
        try:urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception:time.sleep(.2)
    post('/api/load',dict(model=os.environ.get('MODEL','C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf'),device='auto',ctx=131072,kv_type='f16',batch=0,threads=8,speculative=True,draft_max=4,dflash=os.environ.get('DFLASH','1')=='1',lookup=4,split_mode='auto',settings_v=2,connections=int(os.environ.get('CONN','1')),hot_experts=True,live_experts=True,thinking=False,vram_limit_mb=int(os.environ.get('VLIM','0')))).read()
    if 'B' in PARTS:
        okb=0
        for k in range(4):
            na,nb=12000+3000*k,8000+6000*k;z1,z2=str(20011+k*3137),str(50021+k*1913)
            a=T[(k*7919)%(len(T)-na):][:na];b=T[(k*12007+40000)%(len(T)-nb):][:nb]
            m=[U_('Read this text.\n\n'+hide(a,'gate',z1)+'\n\nWhat is the gate code hidden in the text? Answer with the number only.')]
            s1,d1,p1=chat(m,60);m+=[A_(s1),U_('Here is a second text.\n\n'+hide(b,'vault',z2)+'\n\nWhat is the vault code hidden in this second text, and what was the gate code in the first text? Answer as: gate=NUMBER vault=NUMBER')]
            s2,d2,p2=chat(m,80);m+=[A_(s2),U_('Repeat the vault code, the number only.')]
            s3,d3,p3=chat(m,40);m+=[A_(s3),U_('In one sentence, what was the second text about?')]
            s4,d4,p4=chat(m,80)
            g=(z1 in s1,z1 in s2 and z2 in s2,z2 in s3 and z1 not in s3);okb+=all(g)
            print('%s B%d %s codes %s %s | 1: %s -> %r | 2: %s -> %r | 3: %s -> %r | 4: %s -> %r'%(tag,k,'ok' if all(g) else 'MISS',z1,z2,pt(p1),s1[:40],pt(p2),s2[:60],pt(p3),s3[:40],pt(p4),s4[:300]),flush=True)
        print('%s B: %d of 4 continued chats right'%(tag,okb),flush=True)
    if 'M' in PARTS:                                    # several connections (CONN=2 or more): that many hidden-code chats sent at the same moment, 4 rounds
        import threading
        nc=int(os.environ.get('CONN','2'));okm=0;res={}
        def one(r,i):
            MC=int(os.environ.get('MCHARS','9000'));na=MC+(2500*i+1500*r if MC>=9000 else 300*i+200*r);     # (MCHARS=3500: two prompts fit one piece, so they are read in one pass)
            z=str(30011+r*977+i*4211);a=T[(r*5003+i*17011)%(len(T)-na):][:na]
            s,d,pr=chat([U_('Read this text.\n\n'+hide(a,'gate',z)+'\n\nWhat is the gate code hidden in the text? Answer with the number only.')],60);res[(r,i)]=(z in s,z,s[:30],pt(pr))
        for r in range(4):
            th=[threading.Thread(target=one,args=(r,i)) for i in range(nc)]
            for t in th:t.start()
            for t in th:t.join()
            for i in range(nc):
                g=res[(r,i)];okm+=g[0];print('%s M%d.%d %s code %s -> %r | %s'%(tag,r,i,'ok' if g[0] else 'MISS',g[1],g[2],g[3]),flush=True)
        print('%s M: %d of %d codes found with %d connections'%(tag,okm,4*nc,nc),flush=True)
    if 'E' in PARTS:
        qs=('Write a complete Python command line todo app with a JSON file store.','Write a C++ class for a 3D vector with operators, length, dot and cross products, and a small test in main.',
            'Write a JavaScript function that parses a CSV string with quoted fields into an array of objects, with tests.','Write a Rust program that counts word frequencies in a file and prints the top ten.',
            'Write a Python class for an LRU cache with get and put in O(1), and unit tests.','Write a C program that reads integers from stdin and prints them sorted with quicksort.')
        r=[]
        if os.environ.get('WARM'):chat([U_('Write a Go program that prints the first twenty prime numbers.')],300)     # (a first reply after a load is slow: not counted)
        for i,q in enumerate(qs*int(os.environ.get('ROUNDS','1'))):
            s,d,pr=chat([U_('Project notes, for background only:\n\n'+T[5000+i*4500:][:3400]+'\n\nNow a task that has nothing to do with the notes. '+q)],400)
            sp=d.get('spec') or {}
            r.append(d.get('gen_tps',0))
            print('%s E%d %s | reply %d tokens at %.1f tok/s, %s checks (%.2f ms a check, %.2f words a check) | starts %r'%(tag,i,pt(pr),d.get('n_gen',0),d.get('gen_tps',0),sp.get('checks'),1000*d.get('gen_s',0)/max(1,sp.get('checks') or 1),d.get('n_gen',0)/max(1,sp.get('checks') or 1),s[:60]),flush=True)
        print('%s E: replies %s tok/s; mean %.1f'%(tag,' '.join('%.1f'%v for v in r),sum(r)/len(r)),flush=True)
    if 'P' in PARTS:                                    # pictures: a text with a hidden code and a picture of four coloured quarters (as rebuild/referee/long-chat.py
        import zlib,struct,base64                       # makes them); then, in the same chat, a second text with a second code and a question about the picture
        QC=[((220,30,30),(30,180,60),(40,70,220),(240,210,40)),((240,240,240),(150,50,190),(255,140,20),(20,20,20)),((40,70,220),(220,30,30),(240,210,40),(30,180,60))]
        QN=[('red','green','blue','yellow'),('white','purple','orange','black'),('blue','red','yellow','green')]
        def png(k,w=1280,h=800):
            q=QC[k];a=b'\0'+bytes(q[0])*(w//2)+bytes(q[1])*(w//2);b=b'\0'+bytes(q[2])*(w//2)+bytes(q[3])*(w//2);rows=a*(h//2)+b*(h//2)
            c=lambda t,d:struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
            return 'data:image/png;base64,'+base64.b64encode(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+c(b'IDAT',zlib.compress(rows,1))+c(b'IEND',b'')).decode()
        okp=0
        for k in range(3):
            z1,z2=str(81001+k*733),str(92003+k*517);a=T[(k*9001)%(len(T)-14000):][:14000];b=T[(k*6007+30000)%(len(T)-12000):][:12000];n=QN[k]
            m=[dict(role='user',content='Read this text.\n\n'+hide(a,'gate',z1)+'\n\nNow look at the picture: it has four quarters, each of one colour. Answer as: gate=NUMBER top-left=COLOUR bottom-right=COLOUR',images=[png(k)])]
            s1,d1,p1=chat(m,60);m+=[A_(s1),U_('Here is a second text.\n\n'+hide(b,'vault',z2)+'\n\nWhat is the vault code hidden in this second text, and what colour was the top-right quarter of the picture? Answer as: vault=NUMBER top-right=COLOUR')]
            s2,d2,p2=chat(m,60)
            g=(z1 in s1,n[0] in s1.lower() and n[3] in s1.lower(),z2 in s2,n[1] in s2.lower());okp+=all(g)
            print('%s P%d %s (code, colours, second code, colour: %s) codes %s %s colours %s | 1: %s -> %r | 2: %s -> %r'%(tag,k,'ok' if all(g) else 'MISS',' '.join('yes' if x else 'NO' for x in g),z1,z2,n,pt(p1),s1[:80],pt(p2),s2[:80]),flush=True)
        print('%s P: %d of 3 picture chats right'%(tag,okp),flush=True)
    if 'C' in PARTS:
        nl=int(os.environ.get('LONGCHARS','232000'))
        for k in range(2):
            z=str(70001+k*4099);x=LONG[k*3000:][:nl]
            m=[U_('Read this text.\n\n'+hide(x,'gate',z)+'\n\nWhat is the gate code hidden in the text? Answer with the number only.')]
            s1,d1,p1=chat(m,60);m+=[A_(s1),U_('In three sentences, what is the text about?')]
            s2,d2,p2=chat(m,200)
            print('%s C%d %s code %s | %s -> %r | then %s, reply %d tokens at %.1f tok/s -> %r'%(tag,k,'ok' if z in s1 else 'MISS',z,pt(p1),s1[:40],pt(p2),d2.get('n_gen',0),d2.get('gen_tps',0),s2[:700]),flush=True)
    print('%s free RAM: %d MB before the load, least %d MB'%(tag,RAM[0],RAM[1]),flush=True)
    post('/api/unload',{}).read();time.sleep(3)
finally:p.terminate();p.wait();time.sleep(3)
for l in open(W+'/log.txt',errors='replace'):
    if any(w in l for w in ('BF16','error','long prompts are read','16 tokens at a time','whole numbers','conversations','at once','second version','tiles','image','picture','page-lock','locked buffers','not used','refus','RAM pool')):print(l.strip()[:300])
