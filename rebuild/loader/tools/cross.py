# rebuild/loader: S2 analysis (see README.md). Env: BASE_CPP (load.cpp at d1ed5db), AST_JSON, REFS_JSON.
import os
import json,re
d=json.load(open(os.environ.get('REFS_JSON','/tmp/refs.json'))); decls=d['decls']; refs=d['refs']
secs=[('devices',736),('headers',798),('hparams',889),('drafters',1586),('placement',1730),('ssd',2248),('alloc',2415),('read',2765),('rearrange',2893),('bind',2950),('kv',3595),('sched',3622),('reserve',3720),('end',3820)]
def sec(l):
    if l<736: return 'state'
    for i in range(len(secs)-1):
        if secs[i][1]<=l<secs[i+1][1]: return secs[i][0]
    return 'end'
src=open(os.environ.get('BASE_CPP','/tmp/base.cpp')).read().split('\n')
promote=set()
for k,(n,kind,l0,l1,t) in decls.items():
    if kind!='VarDecl': continue
    ss={sec(x) for x in refs.get(k,[])}; ds=sec(l0)
    if ds=='state' or ss-{ds}: promote.add(k)
changed=True
while changed:
    changed=False
    for k in list(promote):
        n,kind,l0,l1,t=decls[k]
        if 'lambda' in t:
            for k2,(n2,kd2,a,b,t2) in decls.items():
                if k2 in promote or kd2!='VarDecl': continue
                if any(l0<=x<=l1 for x in refs.get(k2,[])) and sec(a)==sec(l0):
                    promote.add(k2); changed=True; print('via lambda',n,'->',n2)
for k,(n,kind,l0,l1,t) in sorted(decls.items(),key=lambda x:x[1][2]):
    if kind=='VarDecl':
        if k in promote: print('PROMOTE',l0,sec(l0),n,sorted({sec(x) for x in refs.get(k,[])}),t[:50])
    else:
        uses=sorted({sec(i+1) for i in range(733,3820) if re.search(r'\b'+n+r'\b',src[i].split('//')[0])})
        print('TYPE',l0,n,uses)
