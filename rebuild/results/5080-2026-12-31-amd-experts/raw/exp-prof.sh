# exp-prof.sh: the stages of a check in normal use (VRAM experts following), AMD's choices against NVIDIA's on the 5080; every start from the same learned experts
eval "$(sed -n '2,5p' /c/dev/referee/hcr-emu.sh)"; O=/c/dev/referee/exp-emu
B=$(echo "$S" | sed 's/,TIERLM_DRAFT_COST=0//; s/,TIERLM_DRAFT_ADAPT=0//'),TIERLM_Q4X_HC_READ=0,TIERLM_Q4X_HC_ST=1,TIERLM_Q4X_GAPS=1,TIERLM_Q4X_PROF=32
NV=TIERLM_KV_LAYERS_RAM=0,TIERLM_Q4X_GAPS=1,TIERLM_Q4X_PROF=32
python rebuild/referee/ab.py $X $N lookup=4 --seed --temp 0 --turns 1 --n 800 --prompts python,human,essay --tag ep- --set amd=$B --set nv=$NV > $O/prof.txt 2>&1
grep "ms a check\|, turn\|LOAD FAILED\|ERROR" $O/prof.txt
for w in amd nv; do python - "C:/dev/referee/ab-st2/ep-$w-1.log" $w <<'P'
import re,sys,collections
st=collections.defaultdict(lambda: collections.defaultdict(float)); n=collections.Counter(); wall=collections.defaultdict(float); cur=None; ex=[]
for l in open(sys.argv[1],encoding='utf-8',errors='replace'):
    m=re.search(r'\[q4x prof\] check on the card, (\d+) tokens?, (\d+) calls: ([\d.]+) ms',l)
    if m: cur=int(m[1]); k=int(m[2]); n[cur]+=k; wall[cur]+=k*float(m[3]); continue
    if '[q4x prof] ' in l and ' calls: ' in l: cur=None; continue
    m=re.search(r'\[q4x prof\]    (.+?)\s+([\d.]+) ms',l)
    if m and cur: st[cur][m[1].strip()]+=k*float(m[2])
    m=re.search(r'\[ram experts\].*processor ([\d.]+) ms, card waits ([\d.]+)',l)
    if m: ex.append((float(m[1]),float(m[2])))
T=sum(n.values()); print('== %s: %d checks timed, widths %s; card waits for the processor %.2f ms a step (mean of %d lines)'%(sys.argv[2],T,dict(sorted(n.items())),sum(x[1] for x in ex)/max(1,len(ex)),len(ex)))
print('   all widths: %.2f ms a check'%(sum(wall.values())/max(1,T)))
for w in sorted(n):
    print('   width %d (%d checks): %.2f ms; '%(w,n[w],wall[w]/n[w])+', '.join('%s %.2f'%(a,b/n[w]) for a,b in sorted(st[w].items(),key=lambda x:-x[1])[:12]))
P
done
