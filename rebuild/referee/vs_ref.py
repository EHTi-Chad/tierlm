# A model's word-by-word predictions against an exact calculation (gptoss_ref.py, gemma4_ref.py):
#   TIERLM_STEP_TOP=300 tierlm-logits MODEL --step @ids.txt > step.txt     (TIERLM_ENGINE=2 and the setup to test)
#   python vs_ref.py ref.npy step.txt [more.txt ...]
# Right so far: mean KL 0.002 to 0.01 and 96% or more of the top words. Chat models: test on a chat turn in the model's own format, not on plain text.
import sys,math,numpy as np
O=np.load(sys.argv[1]).astype(np.float64)
for f in sys.argv[2:]:
    R=[{int(a):float(b) for a,b in (x.split(':') for x in l.split()[1:])} for l in open(f)]; n=min(len(R),len(O))
    if not n: print(f,'nothing'); continue
    kl=[sum(math.exp(O[t,i])*(O[t,i]-v) for i,v in R[t].items()) for t in range(n)]
    print('%-24s %d tokens, mean KL %.4f median %.5f, same top word %.1f%%, first bad word %s'%(f,n,np.mean(kl),np.median(kl),100*np.mean([O[t].argmax()==max(R[t],key=R[t].get) for t in range(n)]),next((t for t in range(n) if kl[t]>1),None)))
