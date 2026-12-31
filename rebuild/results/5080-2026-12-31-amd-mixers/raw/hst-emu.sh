# hst-emu.sh: the mixer in two launches (TIERLM_Q4X_HC_ST) with AMD's choices on the 5080: against three launches, and against NVIDIA's one (which must write the same text). $1: ab or prof
eval "$(sed -n '2,5p' /c/dev/referee/hcr-emu.sh)"; O=/c/dev/referee/hcr-emu
R="python rebuild/referee/ab.py $X $N lookup=0 --hold --same --temp 0"; OFF=$S,TIERLM_Q4X_HC_READ=0
if [ "$1" = prof ]; then
  $R --turns 1 --n 400 --prompts python --tag hq- --set one=$S,TIERLM_Q4X_HC_READ=1,TIERLM_Q4X_PROF=32 --set two=$OFF,TIERLM_Q4X_HC_ST=1,TIERLM_Q4X_PROF=32 > $O/prof2.txt 2>&1; grep "ms a check\|same\|DIFF" $O/prof2.txt
  for w in one two; do echo "== $w"; grep -h "\[q4x prof\]" /c/dev/referee/ab-st2/hq-$w-1.log | cut -c11-150 | awk '/check on the card/{n++} n==2' | grep "check on\|mixer"; done
else $R --turns 2 --n 400 --prompts python,essay --tag ht- --set off=$OFF --set two=$OFF,TIERLM_Q4X_HC_ST=1 > $O/ab2.txt 2>&1; grep "ms a check\|, turn\|same\|DIFF" $O/ab2.txt; grep -h "two launches" /c/dev/referee/ab-st2/ht-two-1.log; fi
