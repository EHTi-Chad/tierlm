import sys,os,re,glob
# cmp.py BASE NEW [six]  BASE has t/ u/ calls (or /tmp/rv style t-post u-post)
base,new=sys.argv[1],sys.argv[2]; sets=['t'] if len(sys.argv)>3 else ['t','u']
def norm(b): return re.sub(rb'/tmp/[A-Za-z0-9_.-]+',b'/tmp/X',b)
tot=0
for s in sets:
    bd=os.path.join(base,s,'calls') if os.path.isdir(os.path.join(base,s)) else base.replace('X',s)
    nd=os.path.join(new,s,'calls')
    bf=sorted(os.listdir(bd)); nf=sorted(os.listdir(nd))
    if bf!=nf: print(s,'file lists differ',len(bf),len(nf))
    diff={'out':0,'rc':0,'env':0,'err':0}; n=0
    for f in bf:
        if f not in nf: continue
        a=open(os.path.join(bd,f),'rb').read(); b=open(os.path.join(nd,f),'rb').read()
        k=f.split('.')[1]
        if k=='err': a,b=norm(a),norm(b)
        if a!=b:
            diff[k]+=1
            if diff[k]<=3: print('DIFF',s,f)
        if k=='out': n+=1
    print(s,'calls',n,'diffs',diff); tot+=sum(diff.values())
print('TOTAL DIFFS',tot)
