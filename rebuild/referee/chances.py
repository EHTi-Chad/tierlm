# chances.py EXE MODEL [key=json ...] --set none --set off=TIERLM_X=0 --set on=TIERLM_X=1 [--n 400]: does guessing change how likely the words are?
# Each prompt asks for a fixed opening and then one word of the model's choice, so that word is drawn hundreds of times after the very same text; its counts
# are compared with the first set's (chi-square), and how often the likeliest words came (a rule that looks at the drawn guess leans to those).
# A set named "none" loads without guessing, prompt lookup included. A long reply comes first in each start: the guess rule needs its timings. Server, folders and rules: as ab.py.
# Uses the graphics card: one test at a time. The counts are kept in chances.json in AB_WORK.
import argparse,collections,json,math,os,re,subprocess,time,urllib.request
REPO=os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); U='http://127.0.0.1:8047'
MODELS=os.environ.get('MODELS','C:/tierlm/models'); WORK=os.environ.get('AB_WORK','C:/dev/referee/ab'); os.makedirs(WORK,exist_ok=True)
P={'animal':('My favourite animal in the whole wide world is the','an animal'),'city':('Next summer I would really like to go and visit','a city')}
a=argparse.ArgumentParser(); a.add_argument('exe'); a.add_argument('model'); a.add_argument('kv',nargs='*'); a.add_argument('--set',action='append',default=[],dest='sets')
a.add_argument('--n',type=int,default=400); a.add_argument('--temp',type=float,default=1.0); a.add_argument('--ask',action='append',default=[]); o=a.parse_args()
if o.ask: P={x.split('|')[0]:tuple(x.split('|')[1:3]) for x in o.ask}   # --ask "name|opening|a kind of word": prompts of your own (Qwen4 always says red and Kyoto to the two above: no test)
def post(p,b): return urllib.request.urlopen(urllib.request.Request(U+p,json.dumps(b).encode(),{'Content-Type':'application/json'}),timeout=1800)
def chat(q,n):
    t='';d={}
    for l in post('/api/chat',{'messages':[{'role':'user','content':q}],'temperature':o.temp,'max_tokens':n,'workspace':False,'commands':False,'screenshots':False,'top_p':.95,'top_k':20,'min_p':.05,'repeat_penalty':1,'presence_penalty':0,'merge_tokens':True}):
        if not l.startswith(b'data: {'): continue
        j=json.loads(l[6:]); t+=''.join(map(str,j.get('texts',[])))+(str(j.get('text','')) if j.get('type')=='token' else '')
        if j.get('type')=='done': d=j
        if j.get('type')=='error': raise SystemExit(str(j)[:300])
    return t,d
def pval(x,df):                                                        # (chi-square's upper tail, Wilson and Hilferty)
    return 1.0 if df<1 else .5*math.erfc(((x/df)**(1/3)-(1-2/(9*df)))/math.sqrt(2/(9*df))/math.sqrt(2))
R={}
for s in o.sets:
    name,_,v=s.partition('='); env={k:x for k,x in os.environ.items() if not k.startswith('TIERLM_')}; env.update(y.split('=',1) for y in v.split(',') if y)
    log=open('%s/chances-%s.log'%(WORK,name),'w')
    p=subprocess.Popen([o.exe,'--web',REPO+'/web','--host','127.0.0.1','--port','8047','--settings',WORK+'/settings.json','--models',MODELS,'--detailed-log'],cwd=WORK,env=env,stdout=log,stderr=log,creationflags=0x08000000)
    try:
        for _ in range(200):
            if p.poll() is not None: raise SystemExit('the server stopped: '+log.name)
            try: urllib.request.urlopen(U+'/api/info',timeout=2); break
            except Exception: time.sleep(.3)
        b=dict(model=o.model,device='auto',ctx=131072,kv_type='f16',batch=0,flash_attn=True,speculative=name!='none',dflash=True,draft_max=3,lookup=0 if name=='none' else -1,split_mode='auto',threads=8,thinking=False)
        b.update({k:json.loads(x) for k,x in (y.split('=',1) for y in o.kv)}); post('/api/load',b).read()
        chat('Write a complete Python command line todo app with a JSON file store.',400); t0=time.time(); ck=dr=ac=0
        for q,(f,w) in P.items():
            c=R.setdefault(q,{}).setdefault(name,collections.Counter())
            for _ in range(o.n):
                t,d=chat('Complete this sentence with %s of your choice. Reply with the whole sentence only.\n\n%s ...'%(w,f),20); sp=d.get('spec') or {}
                ck+=sp.get('checks',0); dr+=sp.get('drafted',0); ac+=sp.get('accepted',0)
                m=re.match(re.escape(f)+r'\W*(\w+)',t.strip()); c[m.group(1).lower() if m else '(other)']+=1
        print('%-5s %d replies in %.0f s; %d checks, %d guesses, %d kept'%(name,o.n*len(P),time.time()-t0,ck,dr,ac),flush=True)
    finally: p.terminate(); p.wait(); log.close()
json.dump(R,open(WORK+'/chances.json','w'),indent=1)
for q,r in R.items():
    names=list(r); A=r[names[0]]; top=[w for w,_ in sum(r.values(),collections.Counter()).most_common()]
    print('\n%s: the commonest words, %s'%(q,' / '.join(names)))
    for w in top[:8]: print('   %-12s %s'%(w,'  '.join('%5.1f%%'%(100*r[n][w]/sum(r[n].values())) for n in names)))
    for n in names[1:]:
        B=r[n]; na,nb=sum(A.values()),sum(B.values()); x=0; k=0; ra=rb=0; cells=[]
        for w in top:
            if A[w]+B[w]>=12: cells.append((A[w],B[w]))
            else: ra+=A[w]; rb+=B[w]
        if ra+rb: cells.append((ra,rb))
        for u,v in cells: e=(u+v)*na/(na+nb); g=(u+v)*nb/(na+nb); x+=(u-e)**2/e+(v-g)**2/g
        lean=[(A[w]/na,B[w]/nb) for w in top[:1]]+[(sum(A[w] for w in top[:3])/na,sum(B[w] for w in top[:3])/nb)]
        print('   %s against %s: chi-square %.1f over %d groups, p = %.3f; likeliest word %.1f%% -> %.1f%%, first three %.1f%% -> %.1f%%'%(n,names[0],x,len(cells),pval(x,len(cells)-1),100*lean[0][0],100*lean[0][1],100*lean[1][0],100*lean[1][1]))
