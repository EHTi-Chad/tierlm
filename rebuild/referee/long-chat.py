# long-chat.py TAG [key=json ...]: a long chat's small turns, timed (Qwen4 NVFP4, 256K, DFlash 2, the test server of nemochonk/nc.py, already
# started): a first message of about WORDS (20,000) tokens of this repo's code, then short questions, as an agent's tool steps are.
# GAP=s: idle seconds before each turn (a tool running). PICS=1 (or quads: four quarters of one colour): every turn also brings a picture of 1,280 x 800, as a screenshot does.
# ASK='q1|q2': other questions. SAY=1: prints the replies.
# Prints each turn's prompt (tokens in all, read anew, seconds) and reply. Uses the graphics card.
import sys,json,os,time,urllib.request,zlib,struct,base64
Q=[((220,30,30),(30,180,60),(40,70,220),(240,210,40)),((240,240,240),(150,50,190),(255,140,20),(20,20,20)),((40,70,220),(220,30,30),(240,210,40),(30,180,60))]
def quads(k,w=1280,h=800):                      # four quarters of one colour each: top left, top right, bottom left, bottom right
    q=Q[(k-1)%len(Q)]; a=b'\0'+bytes(q[0])*(w//2)+bytes(q[1])*(w//2); b=b'\0'+bytes(q[2])*(w//2)+bytes(q[3])*(w//2)
    return a*(h//2)+b*(h//2)
def png(k,w=1280,h=800):
    rows=quads(k) if os.environ.get('PICS')=='quads' else b''.join(b'\0'+bytes(v for x in range(w) for v in ((x*(k+2)//9)&255,(y*(k+3)//7)&255,((x//40+y//40+k)%2)*200)) for y in range(h))
    c=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
    return 'data:image/png;base64,'+base64.b64encode(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+c(b'IDAT',zlib.compress(rows,1))+c(b'IEND',b'')).decode()
U='http://127.0.0.1:8043'; R='C:/dev/tierlm-rebuild/'
src=''.join(open(R+f,encoding='utf-8',errors='replace').read() for f in ('src/speculate.cpp','src/model/state.cpp','src/model/kv.cpp','src/model/attn.cpp','src/model/build.cpp'))
CH=int(os.environ.get('CHARS','66000')); TURNS=int(os.environ.get('TURNS','5'))
msgs=[{'role':'user','content':'Here is some C++ code. Read it, then answer in one short sentence: what is it for?\n\n'+src[:CH]}]
ask=['Name one function in it.','What does that function return? One sentence.','Here is more code:\n\n'+src[CH:CH+3600]+'\n\nIn one sentence, what does it do?','Name one variable in that last piece.','Say "done".','Say "ok".'][:TURNS]
def turn(n=60):
    b={'messages':msgs,'temperature':1,'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'top_p':.95,'top_k':20,'min_p':.05,'repeat_penalty':1,'presence_penalty':0,'merge_tokens':True}
    r=urllib.request.urlopen(urllib.request.Request(U+'/api/chat',json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600); d=None; t=[]
    for l in r:
        if not l.startswith(b'data: '): continue
        try: j=json.loads(l[6:])
        except Exception: continue
        if j.get('type')=='done': d=j
        elif 'texts' in j: t+=[str(x) for x in j['texts']]
        elif 'text' in j: t.append(str(j['text']))
        elif 'error' in j: print('ERROR',str(j)[:200])
    return d,''.join(t)
if os.environ.get('ASK'): ask=os.environ['ASK'].split('|')      # questions of one's own
tag=sys.argv[1] if len(sys.argv)>1 else ''
for i in range(len(ask)+1):
    if i: time.sleep(float(os.environ.get('GAP','0')))
    t0=time.time(); d,t=turn(); w=time.time()-t0
    if i==0 and os.environ.get('SHOW'): print(json.dumps(d)[:1500])
    new=d.get('n_prompt_new',d.get('n_prompt',0)-d.get('n_cached',0)); 
    print('%s turn %d: %s | %.2f s in all | reply %d tok %.0f tok/s'%(tag,i,' '.join('%s=%s'%(k,round(v,3) if isinstance(v,float) else v) for k,v in d.items() if any(s in k for s in ('prompt','prefill','cache','first')) and not isinstance(v,(dict,list))),w,d['n_gen'],d['gen_tps']),flush=True)
    if os.environ.get('SAY'): print('    ',repr(t[:400]))
    msgs.append({'role':'assistant','content':t})
    if i<len(ask): msgs.append({'role':'user','content':ask[i],**({'images':[png(i)]} if os.environ.get('PICS') else {})})
