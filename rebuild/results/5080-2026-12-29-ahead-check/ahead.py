# ahead.py TAG [ENV=V ...]: one start of the released 0.9.16 server (C:/dev/referee/check-ahead/bin) on port 8062, its own folder s-TAG with the same
# learned experts every start. 128K, f16. Settings from the environment:
#   VLIM=8000 hold the card to that many MB (0: whole)   MODEL=path   CONN=n connections   PARTS=letters, in the order given
#   FIXED=1: no guessing, VRAM experts don't move (greedy texts can then be compared); else as users have it (DFlash 4, lookup 4, experts following)
# Parts: H hidden codes at about 2,500, 10,000 and 60,000 tokens (new chats)   T a continued chat of six long turns, each with its code, then all codes
#   K 24 hidden codes at 2,300 to 9,000 tokens, new chats   L a 60,000-token prompt with a code   R 800-token replies after a 10,000-token prompt, three (and one short code question)
#   S a long prompt stopped after 1, 3 and 6 s, each followed at once by another prompt with a code   M CONN chats at once, 4 rounds
#   F experts following: six prompts of 9,000 tokens on different subjects with short replies between, codes asked   Q one short question
# Every answer goes to s-TAG/answers.json (compare.py). Prints one line a result, the least free RAM and card memory. Run it under lock.sh.
import ctypes,http.client,json,os,re,shutil,subprocess,sys,threading,time,urllib.request
sys.stdout.reconfigure(encoding='utf-8',errors='replace')
tag=sys.argv[1];B='C:/dev/referee/check-ahead';W=B+'/s-'+tag;PORT=8062;U='http://127.0.0.1:%d'%PORT
G=os.environ.get;PARTS=G('PARTS','H');FIXED=G('FIXED')=='1';VLIM=int(G('VLIM','0'));CONN=int(G('CONN','1'));MODEL=G('MODEL','C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf')
shutil.rmtree(W,ignore_errors=True);shutil.copytree('C:/dev/referee/qsa/srv/tierlm-usage',W+'/tierlm-usage')
env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')};env.update(x.split('=',1) for x in sys.argv[2:])
def doc(*f):return re.sub(r'\d{5,}','',''.join(open(B+'/docs/'+x,encoding='utf-8').read() for x in f))
T=doc('ARCHITECTURE.md','GETTING_STARTED.md','FAQ.md','TOOLS.md','CONSOLE.md','API.md','README.md')
class MS(ctypes.Structure):_fields_=[('len',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in('tp','ap','tpf','apf','tv','av','aev')]
def ram():
    m=MS();m.len=ctypes.sizeof(MS);ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m));return m.ap>>20
def card():return int(subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True).stdout.split()[0])
low=[ram()];before=low[0];part=[low[0]]
def watch():
    while True:
        r=ram();low[0]=min(low[0],r);part[0]=min(part[0],r);time.sleep(.25)
threading.Thread(target=watch,daemon=True).start()
log=open(W+'/log.txt','w')
p=subprocess.Popen([B+'/bin/tierlm-server.exe','--web',B+'/web','--host','127.0.0.1','--port',str(PORT),'--settings',W+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=W,stdout=log,stderr=log,env=env,creationflags=0x08000000)
open(W+'/pid','w').write(str(p.pid))
def post(q,b):return urllib.request.urlopen(urllib.request.Request(U+q,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800)
def body(ms,n):return dict(messages=ms,max_tokens=n,workspace=False,commands=False,screenshots=False,merge_tokens=True,temperature=0,top_p=.95,top_k=20,min_p=.05,repeat_penalty=1,think=False)
ANS={}
def chat(ms,n,name):
    s='';d={};pr={}
    try:
        for l in post('/api/chat',body(ms,n)):
            if l.startswith(b'data: {'):
                j=json.loads(l[6:]);s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
                if j.get('type')=='prompt' or 'prompt_tps' in j:pr={k:j.get(k) for k in('n_prompt','n_new','reused','prompt_tps')}
                if j.get('type') in('done','error'):d=j
    except Exception as e:d={'type':'error','what':repr(e)}
    if d.get('type')!='done':print('  NOT DONE %s: %s'%(name,json.dumps(d)[:300]),flush=True)
    ANS[name]=s;return s,d,pr
u=lambda x:dict(role='user',content=x);a_=lambda x:dict(role='assistant',content=x)
def hide(x,z,f=3):return x[:len(x)//f]+'\n\nRemember: the gate code is '+z+'.\n\n'+x[len(x)//f:]
def cut(at,n):at%=max(1,len(T)-n);return T[at:at+n]
def pt(q):return '%s tokens (%s new) %.0f tok/s'%(q.get('n_prompt'),q.get('n_new'),q.get('prompt_tps') or 0)
ASK='\n\nWhat is the gate code hidden in the text? Answer with the number only.';tot=[0,0]
def code(name,at,n,z,f=3,sum_=False):
    m=[u('Read this text.\n\n'+hide(cut(at,n),z,f)+ASK)];part[0]=ram();s,d,q=chat(m,40,name);ok=z in s;tot[0]+=ok;tot[1]+=1
    print('%s %s %s %s -> %r | %s | least free RAM %d MB'%(tag,name,'ok' if ok else 'MISS',z,s[:40],pt(q),part[0]),flush=True)
    if sum_:
        s,d,q=chat(m+[a_(s),u('In three sentences, what is the text about?')],160,name+'-sum');print('    then',repr(s[:400]),flush=True)
def L_(k):code('L%d'%k,k*21013,207000,str(61007+k*3119),(3,2,5)[k%3],True)
nL=0
try:
    for _ in range(200):
        try:urllib.request.urlopen(U+'/api/info',timeout=2);break
        except Exception:time.sleep(.2)
    b=dict(model=MODEL,device='auto',ctx=131072,kv_type='f16',batch=0,threads=8,speculative=not FIXED,draft_max=4,dflash=not FIXED,lookup=0 if FIXED else 4,split_mode='auto',settings_v=2,connections=CONN,hot_experts=True,live_experts=not FIXED,thinking=False,vram_limit_mb=VLIM)
    t=time.time()
    try:r=post('/api/load',b).read().decode()[:80]
    except urllib.error.HTTPError as e:r='HTTP %d '%e.code+e.read().decode()[:300]
    print('%s load %.0f s, card free %d MiB, free RAM %d MB (%d before) %s'%(tag,time.time()-t,card(),ram(),before,'' if 'HTTP' not in r else r),flush=True)
    for P in PARTS:
        if P=='Q':
            s,d,q=chat([u('Write one sentence about whales.')],60,'Q');print('%s Q %r %s, reply %.1f tok/s'%(tag,s[:120],pt(q),d.get('gen_tps',0)),flush=True)
        if P=='H':
            for i in range(4):code('H2500-%d'%i,i*31013+500,8700+300*i,str(20011+i*3137),(3,2,5,4)[i])
            for i in range(3):code('H10000-%d'%i,i*47017+900,34600+900*i,str(40013+i*2711),(3,2,5)[i])
            L_(nL);nL+=1
        if P=='L':L_(nL);nL+=1
        if P=='K':                                      # 24 hidden codes, 2,300 to 9,000 tokens, each in a new chat
            for i in range(24):code('K%d'%i,i*12007+3000,8200+i*1000,str(21013+i*3307),(3,2,5,4)[i%4])
        if P=='T':
            m=[];zs=[]
            for i in range(6):
                z=str(31019+i*7919);zs.append(z);n=(9000,16000,30000,8000,22000,12000)[i]
                m.append(u('Text number %d.\n\n'%(i+1)+hide(cut(i*39019+7000,n),z,(3,2,4,5,3,2)[i])+'\n\nWhat is the gate code hidden in text number %d? Answer with the number only, then one sentence on what this text is about.'%(i+1)))
                s,d,q=chat(m,90,'T%d'%i);m.append(a_(s));ok=z in s;tot[0]+=ok;tot[1]+=1
                print('%s T%d %s %s -> %r | %s, reply %.0f tok/s'%(tag,i,'ok' if ok else 'MISS',z,s[:160],pt(q),d.get('gen_tps',0)),flush=True)
            m.append(u('List the gate codes of texts 1 to 6 in order, the numbers only.'));s,d,q=chat(m,100,'Tall');k=[z in s for z in zs];tot[0]+=all(k);tot[1]+=1
            print('%s Tall %s %d of 6 -> %r | %s'%(tag,'ok' if all(k) else 'MISS',sum(k),s[:120],pt(q)),flush=True)
        if P=='R':
            for i in range(-1,4):
                qs=('Write a complete Python command line todo app with a JSON file store, with tests.','Write a C++ matrix class with operators, a determinant and an inverse, and a test program.','Write a JavaScript CSV parser with quoted fields and a set of tests.','Write a Python LRU cache with unit tests and a small benchmark.')
                if i<0:chat([u('Write a Go program that prints the first twenty primes.')],200,'warm');continue
                f=i==3;m=[u(qs[i] if f else 'Notes, for background only:\n\n'+cut(5000+i*41000,34600)+'\n\nNow a task that has nothing to do with the notes. '+qs[i])]
                s,d,q=chat(m,800,'R%d'%i);sp=d.get('spec') or {};c=sp.get('checks') or d.get('n_gen',1)
                print('%s R%d %s | %s | reply %d tokens %.1f tok/s, %.2f ms a check, %.2f words a check | card free %d MiB'%(tag,i,'short prompt' if f else 'after a long prompt',pt(q),d.get('n_gen',0),d.get('gen_tps',0),1000*d.get('gen_s',0)/max(1,c),d.get('n_gen',0)/max(1,c),card()),flush=True)
        if P=='S':
            for i,w in enumerate((1,3,6)):
                c=http.client.HTTPConnection('127.0.0.1',PORT,timeout=600);c.request('POST','/api/chat',json.dumps(body([u('Read this.\n\n'+cut(i*17011+3000,207000)+'\n\nWhat is it about?')],40)),{'Content-Type':'application/json'});time.sleep(w)
                c.sock.close();c.close();print('%s S%d stopped after %d s'%(tag,i,w),flush=True)
                code('S%d-a'%i,i*23003+1500,34600,str(52009+i*1303));code('S%d-b'%i,i*13003+9500,9000,str(73009+i*1709))
        if P=='F':
            for i in range(6):
                code('F%d'%i,i*51001+2000,31000,str(83003+i*1511))
                s,d,q=chat([u(('Write a short poem about the sea in French.','Prove that the square root of two is irrational.','Write a SQL query that finds duplicate rows, with an example table.','Explain photosynthesis to a child.','Write a Rust function that reverses a linked list.','List ten capitals of Asia with one fact each.')[i])],250,'F%d-r'%i)
        if P=='M':
            for r_ in range(4):
                th=[threading.Thread(target=code,args=('M%d.%d'%(r_,i),r_*5003+i*17011,(3300,9500,20000,34600)[r_]+700*i,str(30011+r_*977+i*4211))) for i in range(CONN)]
                [x.start() for x in th];[x.join() for x in th]
    print('%s TOTAL %d of %d codes right; least free RAM %d MB (%d before the load); card free now %d MiB; server %s'%(tag,tot[0],tot[1],low[0],before,card(),'alive' if p.poll() is None else 'DEAD rc %s'%p.poll()),flush=True)
    json.dump(ANS,open(W+'/answers.json','w',encoding='utf-8'),indent=1,ensure_ascii=False)
    try:post('/api/unload',{}).read()
    except Exception as e:print('  unload failed',repr(e))
    time.sleep(2)
finally:p.terminate();p.wait();log.close();time.sleep(2)
seen=set()
for l in open(W+'/log.txt',errors='replace'):
    if re.search(r'ahead of|page-lock|RAM pool|tokens at once at most|16 tokens at a time|rror|refus|can.t run|failed|after a prompt read|mem.*free|VRAM lent',l):
        x=re.sub(r'^\d\d:\d\d:\d\d\s+','',l.strip())[:330]
        if x not in seen and len(seen)<30:seen.add(x);print('   |',x)
