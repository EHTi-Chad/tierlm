# equal.py: 0.9.14 against this build from out.jsonl: C++ replies, averages, and ms a check at equal words a check (one line fitted for both: ms = a + b*words + c*build)
import json,numpy as np
R=[json.loads(l) for l in open('C:/dev/referee/n1227/out/out.jsonl')]
R=[r for r in R if r['job']=='cpp' and r['tag'].startswith('cpp') and not r['error']]
for b in('old','new'):
    q=[r for r in R if r['tag'].endswith(b)]
    if q: print(b,len(q),'replies, tokens %d to %d, mean %.1f tok/s (%.1f to %.1f), all tokens over all time %.1f, words a check %.2f, ms a check %.2f'%(min(r['n_gen'] for r in q),max(r['n_gen'] for r in q),np.mean([r['tps'] for r in q]),min(r['tps'] for r in q),max(r['tps'] for r in q),sum(r['n_gen'] for r in q)/sum(r['n_gen']/r['tps'] for r in q),np.mean([r['words_a_check'] for r in q]),np.mean([r['ms_a_check'] for r in q])))
A=np.array([[1,r['words_a_check'],r['tag'].endswith('new')] for r in R],float);y=np.array([r['ms_a_check'] for r in R])
if len(R)>4:
    c,*_=np.linalg.lstsq(A,y,rcond=None);e=y-A@c;s=np.sqrt(e@e/(len(y)-3)*np.linalg.inv(A.T@A)[2,2]);print('this build at equal words a check: %+.2f ms a check (standard error %.2f)'%(c[2],s))
