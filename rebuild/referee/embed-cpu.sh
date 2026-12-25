#!/bin/bash
# embed-cpu/run.sh EXE: embeddings on the processor, ours against ggml's graph: error against the exact answer, and time (first run left out)
cd /c/dev/referee/embed-cpu; X=$1; M=C:/tierlm/models/unsloth/nomic-embed-text-v1.5.Q8_0.gguf
ids() { python -c "print(','.join(['101']+[str(1000+(i*7919)%20000) for i in range($1-2)]+['102']))"; }
for n in 8 40 200 1000; do I=$(ids $n)
 TIERLM_OWN_EMBED=0 TIERLM_EMBED_EXACT=1 $X $M --ids $I -d cpu > e.txt 2>/dev/null
 for o in 1 0; do TIERLM_OWN_EMBED=$o $X $M --ids $I -d cpu > o$o.txt 2>o$o.err; done
 TIERLM_OWN_EMBED=1 TIERLM_EMBED_EXACT=1 $X $M --ids $I -d cpu > ox.txt 2>/dev/null
 python -c "
rd=lambda f:[float(x) for x in open(f).read().split('embedding:')[1].split()]
e=rd('e.txt'); s=sum(x*x for x in e)**.5
print($n,'tokens, error: ours %.5f, ggml %.5f, ours with floats %.2g'%tuple(sum((a-b)**2 for a,b in zip(e,rd(f)))**.5/s for f in ('o1.txt','o0.txt','ox.txt')))"
 for t in 1 8; do for o in 1 0 1 0; do echo "  $t threads, own=$o: $(TIERLM_OWN_EMBED=$o $X $M --ids $I -d cpu -t $t -r 8 2>/dev/null)"; done; done
done; cat o1.err
