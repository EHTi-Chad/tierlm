# rebuild/loader: S2 analysis (see README.md). Env: BASE_CPP (load.cpp at d1ed5db), AST_JSON, REFS_JSON.
import os
import json,sys,bisect,collections
src=open(os.environ.get('BASE_CPP','/tmp/base.cpp'),'rb').read()
nl=[i for i,c in enumerate(src) if c==10]
def line(off): return bisect.bisect_left(nl,off)+1
txt=open(os.environ.get('AST_JSON','/tmp/ast.json')).read()
dec=json.JSONDecoder(); i=0; objs=[]
while True:
    while i<len(txt) and txt[i] not in '{': i+=1
    if i>=len(txt): break
    o,j=dec.raw_decode(txt,i); objs.append(o); i=j
fn=None
for o in objs:
    if o.get('kind')=='CXXMethodDecl' and any(c.get('kind')=='CompoundStmt' for c in o.get('inner',[])): fn=o
body=[c for c in fn['inner'] if c['kind']=='CompoundStmt'][0]
def off(n,key='begin'):
    r=n.get('range',{}).get(key,{})
    if 'offset' in r: return r['offset']
    if 'expansionLoc' in r: return r['expansionLoc'].get('offset')
    return None
decls={}   # id -> (name, kind, line, endline)
for st in body['inner']:
    if st['kind']=='DeclStmt':
        for d in st.get('inner',[]):
            if 'name' in d:
                decls[d['id']]=(d['name'],d['kind'],line(off(st)),line(off(st,'end')),d.get('type',{}).get('qualType',''))
refs=collections.defaultdict(list)
def walk(n):
    if n.get('kind')=='DeclRefExpr':
        rd=n.get('referencedDecl',{})
        if rd.get('id') in decls:
            o=off(n)
            if o is not None: refs[rd['id']].append(line(o))
    for c in n.get('inner',[]) or []: walk(c)
walk(body)
json.dump({'decls':{k:v for k,v in decls.items()},'refs':refs},open(os.environ.get('REFS_JSON','/tmp/refs.json'),'w'))
for k,(name,kind,l0,l1,t) in sorted(decls.items(),key=lambda x:x[1][2]):
    r=refs.get(k,[])
    print(l0,l1,kind,name,'last_use',max(r) if r else '-', 'n',len(r),'|',t[:60])
