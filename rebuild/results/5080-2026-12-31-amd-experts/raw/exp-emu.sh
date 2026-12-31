# exp-emu.sh: where the experts' time of a reply goes with AMD's choices on the 5080 (TIERLM_Q4X_GAPS=1, the light timer), and what two switches that exist already do to it
eval "$(sed -n '2,5p' /c/dev/referee/hcr-emu.sh)"; O=/c/dev/referee/exp-emu; mkdir -p $O
B=$S,TIERLM_Q4X_HC_READ=0,TIERLM_Q4X_HC_ST=1,TIERLM_Q4X_GAPS=1
NV=TIERLM_Q4X_GAPS=1,TIERLM_KV_LAYERS_RAM=0,TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0
python rebuild/referee/ab.py $X $N lookup=0 --hold --same --temp 0 --turns 2 --n 400 --prompts python,essay --tag ex- --set amd=$B --set share=$B,TIERLM_RAMX_SHARE=auto --set tiles=$B,TIERLM_Q4X_TIER_T=1 --set nv=$NV > $O/ab.txt 2>&1
grep "ms a check\|, turn\|same\|DIFF\|brings over\|does them all\|LOAD FAILED\|ERROR" $O/ab.txt
for w in amd share tiles nv; do for t in 1 2; do echo "== $w-$t"; grep -h "\[ram experts\]" /c/dev/referee/ab-st2/ex-$w-$t.log | cut -c1-420; done; done
