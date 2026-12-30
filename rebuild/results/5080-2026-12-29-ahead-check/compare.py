# compare.py TAG TAG...: the answers of several starts of ahead.py, each against the first: how many texts are the same, and where the others part
import json,sys
A=[json.load(open('C:/dev/referee/check-ahead/s-%s/answers.json'%t,encoding='utf-8')) for t in sys.argv[1:]]
for t,b in zip(sys.argv[2:],A[1:]):
    d=[]
    for k in A[0]:
        x,y=A[0][k],b.get(k)
        if x!=y:d.append('%s (from character %d of %d)'%(k,next((i for i,(p,q) in enumerate(zip(x,y or '')) if p!=q),min(len(x),len(y or ''))),len(x)))
    print('%s against %s: %d of %d texts the same%s'%(t,sys.argv[1],len(A[0])-len(d),len(A[0]),'; differ: '+', '.join(d) if d else ''))
