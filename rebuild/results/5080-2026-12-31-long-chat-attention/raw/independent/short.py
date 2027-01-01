# short.py MODEL KV ARMS TURNS: one load an arm a turn, in turns; ms a word of 400-word replies after about 30 and about 1,500 tokens
import json,os,sys,subprocess,time,urllib.request,statistics as S
M,kv,arms,turns=sys.argv[1],sys.argv[2],sys.argv[3].split(','),int(sys.argv[4]); X={a.split('=',1)[0]:json.loads(a.split('=',1)[1]) for a in sys.argv[5:]}; U='http://127.0.0.1:8053'; W='C:/dev/attn-check'; R={}
E={'p':{},'0':{},'1':{'TIERLM_Q4X_ATTN_WIDE':'1'},'2':{'TIERLM_Q4X_ATTN_WIDE':'2'},'o84':{'TIERLM_Q4X_ATT_SPLIT':'84'}}
def req(p,b=None,t=300): return urllib.request.urlopen(urllib.request.Request(U+p,None if b is None else json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=t)
txt=open(W+'/text.txt',encoding='utf-8').read()[:5000]
for t in range(turns):
    for a in (arms if t%2==0 else arms[::-1]):
        exe='C:/dev/attn-check/parent/build-dev/tierlm-server.exe' if a=='p' else 'C:/dev/tierlm-rebuild/build-dev/tierlm-server.exe'
        lg=open(W+'/log-short.txt','a'); s=subprocess.Popen([exe,'--web','C:/dev/tierlm-rebuild/web','--host','127.0.0.1','--port','8053','--settings',W+'/set-short.json','--models',os.environ.get('ROOT','C:/dev/models')],cwd=W,env=dict({k:v for k,v in os.environ.items() if not k.startswith('TIERLM_')},**E[a]),stdout=lg,stderr=lg,creationflags=0x08000000)
        try:
            for _ in range(100):
                try: req('/api/info',t=2); break
                except Exception: time.sleep(.2)
            req('/api/load',dict(dict(model=M,device='auto',ctx=16384,kv_type=kv,threads=8,split_mode='auto',settings_v=2,connections=1,speculative=False,dflash=False,lookup=0,thinking=False),**X)).read()
            for rep in range(2):
                for nm,c in (('30',"Write a long story about a lighthouse keeper."),('1500',txt+'\n\nExplain in detail, in plain prose, how this program works.')):
                    for l in req('/api/chat',dict(messages=[dict(role='user',content=c)],max_tokens=400,temperature=0,repeat_penalty=1,presence_penalty=0,workspace=False,commands=False)):
                        if l.startswith(b'data: {'):
                            j=json.loads(l[6:])
                            if j.get('type')=='done' and rep: R.setdefault((nm,a),[]).append(1000/j['gen_tps'])
        finally: s.terminate(); s.wait()
print(M[-40:],kv)
for nm in ('30','1500'): print('  ',nm.rjust(5),'tokens before: '+' | '.join('%s %s'%(a,' '.join('%.2f'%x for x in R[(nm,a)])) for a in arms),flush=True)
