# picture.py EXE MODEL [NAME=VALUE ...]: loads a model, shows it a picture of four coloured quarters twice, prints what it says. The right
# answers: red, green, blue, yellow; then white, purple, orange, black. Switches after the model go to the server, settings in small letters (dflash=false) to the load. Port 8047; uses the graphics card.
# PICTURE=file.png and ASK="a question": that picture and question after the coloured ones (to read by hand).
# Example: python picture.py C:/dev/referee/full/tierlm-server-own.exe C:/tierlm/models/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf TIERLM_OWN_VRAM=0
import sys,os,json,time,zlib,struct,base64,subprocess,urllib.request
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8047'; W=os.environ.get('AB_WORK','C:/dev/referee/ab')
Q=[((220,30,30),(30,180,60),(40,70,220),(240,210,40)),((240,240,240),(150,50,190),(255,140,20),(20,20,20))]
def png(q,w=640,h=640):
    rows=(b'\0'+bytes(q[0])*(w//2)+bytes(q[1])*(w//2))*(h//2)+(b'\0'+bytes(q[2])*(w//2)+bytes(q[3])*(w//2))*(h//2)
    c=lambda t,d: struct.pack('>I',len(d))+t+d+struct.pack('>I',zlib.crc32(t+d))
    return 'data:image/png;base64,'+base64.b64encode(b'\x89PNG\r\n\x1a\n'+c(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+c(b'IDAT',zlib.compress(rows,1))+c(b'IEND',b'')).decode()
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=600)
os.makedirs(W,exist_ok=True); env={k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')}; A=[x.split('=',1) for x in sys.argv[3:]]; env.update(x for x in A if x[0].isupper())
log=open(W+'/picture.log','w'); p=subprocess.Popen([sys.argv[1],'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',W+'/settings.json','--models','C:/tierlm/models','--detailed-log'],cwd=W,env=env,stdout=log,stderr=log,creationflags=0x08000000)
try:
    for _ in range(200):
        if p.poll() is not None: raise SystemExit('the server stopped: '+W+'/picture.log')
        try: urllib.request.urlopen(U+'/api/info',timeout=2); break
        except Exception: time.sleep(.3)
    post('/api/load',dict(model=sys.argv[2],device='auto',ctx=32768,kv_type='f16',batch=0,flash_attn=True,threads=8,thinking=False)|{k:json.loads(v) for k,v in A if not k.isupper()}).read()
    X=os.environ.get('PICTURE'); C='Four colours, one a quarter: top left, top right, bottom left, bottom right. Name them in that order, colours only.'
    for q,ask,n in [(png(q),C,60) for q in Q]+([('data:image/png;base64,'+base64.b64encode(open(X,'rb').read()).decode(),os.environ.get('ASK','What does this picture show? Read its text.'),400)] if X else []):
        s=''
        for l in post('/api/chat',dict(messages=[{'role':'user','content':ask,'images':[q]}],
                temperature=0,max_tokens=n,workspace=False,commands=False,screenshots=False,repeat_penalty=1,merge_tokens=True)):
            if not l.startswith(b'data: {'): continue
            j=json.loads(l[6:]); s+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
            if j.get('type')=='error': s+=' ERROR '+str(j)[:300]
        print(s.strip().replace('\n',' '))
finally: p.terminate(); p.wait(); log.close()
