# cut.sh : Qwen3.8-9B with its own block, sampling: do the words follow the model's chances, the old cutting and the new; then the speed of both
cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check; W=C:/dev/referee/faster; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; M=C:/tierlm/models/empero-ai/Qwen3.8-9B-Distill-GGUF/Qwen3.8-9B-Q8_0.gguf
for d in 1 2; do for s in old new; do rm -f $W/c-$s$d.txt; O=; [ $s = old ] && O=,TIERLM_SPEC_CUT_OLD=1
python rebuild/referee/ab.py $X $M lookup=0 draft_max=$d --turns 1 --n 1500 --prompts human,python,essay,castle,nico --tag c$d- --set $s=TIERLM_SPEC_ROWS=$W/c-$s$d.txt,TIERLM_Q4X_CARD_SAMPLING=0$O | grep -E 'tok/s,|ERROR|FAILED|loaded'; done; done
python rebuild/referee/rows.py $W/c-old1.txt $W/c-new1.txt $W/c-old2.txt $W/c-new2.txt
python rebuild/referee/ab.py $X $M lookup=0 draft_max=2 --turns 3 --n 1000 --prompts human,python,essay --tag cs- --set new --set old=TIERLM_SPEC_CUT_OLD=1 | sed -n '/^averages/,$p'
