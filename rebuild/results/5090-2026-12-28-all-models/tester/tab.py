import json,os
D='C:/dev/referee/n1227/tester/';R={}
for s in ('off1','on1','on2','off2','on3','off3'):
    f=D+s+'/every.jsonl'
    if os.path.exists(f):
        for l in open(f,encoding='utf-8'): r=json.loads(l);R.setdefault(r['name'],{})[s]=r
def g(r,k): v=r.get(k); return (v[1] if isinstance(v,list) else v) or 0
for n,x in R.items():
    print('##',n)
    for s,r in x.items(): print('  %-5s right %s/4 codes %s | code %s essay %s after %s | p36 %s p120 %s | load %s%s%s'%(s,r.get('asked'),''.join('Y' if r[k][2] else 'N' for k in('prompt36','prompt120') if k in r),r.get('code'),r.get('essay'),r.get('after'),g(r,'prompt36'),g(r,'prompt120'),r.get('load'),' WRONG %s'%r['wrong'] if r.get('wrong') else '',' ERROR '+r['error'] if r.get('error') else ''))
    o=[]
    for k in('code','essay','after','prompt36','prompt120'):
        a=[g(r,k) for s,r in x.items() if s[:2]=='of' and g(r,k)];b=[g(r,k) for s,r in x.items() if s[:2]=='on' and g(r,k)]
        if a and b:o.append('%s %+.1f%%'%(k,100*((sum(b)/len(b))/(sum(a)/len(a))-1)))
    print('   ON v OFF:',' '.join(o))
