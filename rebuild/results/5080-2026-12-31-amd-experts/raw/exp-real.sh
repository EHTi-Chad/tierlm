# exp-real.sh: the card's share of the RAM experts (TIERLM_RAMX_SHARE=auto) with AMD's choices as users have it: VRAM experts following, the guess width adapting; every start from the same learned experts
eval "$(sed -n '2,5p' /c/dev/referee/hcr-emu.sh)"; O=/c/dev/referee/exp-emu; mkdir -p $O
B=$(echo "$S" | sed 's/,TIERLM_DRAFT_COST=0//; s/,TIERLM_DRAFT_ADAPT=0//'),TIERLM_Q4X_HC_READ=0,TIERLM_Q4X_HC_ST=1,TIERLM_Q4X_GAPS=1
echo "switches: $B"
python rebuild/referee/ab.py $X $N lookup=4 --seed --temp 0 --turns 3 --n 800 --prompts python,human,essay --tag er- --set amd=$B --set share=$B,TIERLM_RAMX_SHARE=auto > $O/real.txt 2>&1
grep "ms a check\|, turn\|brings over\|does them all\|LOAD FAILED\|ERROR\|  amd \|  share " $O/real.txt
for w in amd share; do for t in 1 2 3; do echo "== $w-$t"; grep -h "\[ram experts\]" /c/dev/referee/ab-st2/er-$w-$t.log | sed 's/(sorting[^)]*)//' | cut -c1-260; done; done
