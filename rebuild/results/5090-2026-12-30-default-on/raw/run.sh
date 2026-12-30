# the six and the map on by default: text against all seven off, in several setups; then a plain start in the chat page
cd /c/dev/tierlm-rebuild; O=C:/dev/referee/default-on; X=C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-server.exe; M=G:/Models; export MODELS=$M
Q=$M/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf; I=$M/unsloth/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf; FN=$M/unsloth/Qwen3.8-Flash-Next/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf
F=TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0; Z=$(for s in GDN_ONE PLAN_FAST COMMIT_ASYNC TAPS_ONE ATTN_ONE GROUP PICKS; do printf ,TIERLM_Q4X_$s=0; done)
seen() { grep -hoE "asked for, not used.*|TIERLM_Q4X_(GDN_ONE|PLAN_FAST|COMMIT_ASYNC|TAPS_ONE|ATTN_ONE)" $1 | sort | uniq -c; }
S=rebuild/referee
for step in "$@"; do echo "=== $step $(date +%H:%M:%S)"; case $step in
 text)  export AB_WORK=$O/ab; python $S/ab.py $X $Q ctx=262144 lookup=0 --hold --same --temp 0 --turns 1 --n 100 --prompts python --tag first- none=$F >/dev/null 2>&1
        python $S/ab.py $X $Q ctx=262144 lookup=0 --hold --same --temp 0 --turns 2 --n 900 --prompts python,human,essay --tag t- --set plain=$F --set off=$F$Z | grep -v "      "; echo "plain:"; seen $O/ab/t-plain-1.log; echo "off:"; seen $O/ab/t-off-1.log;;
 cc8)   AB_WORK=$O/ab python $S/ab.py $X $Q ctx=262144 lookup=0 --temp 0 --turns 1 --n 200 --prompts python --tag c- --set cc8=$F,TIERLM_Q4X_TEST_CC=8 | grep "tok/s"; echo "as an RTX 40 (none expected):"; seen $O/ab/c-cc8-1.log;;
 conns) for s in plain=TIERLM_DRAFT_ADAPT=0 off=TIERLM_DRAFT_ADAPT=0$Z; do AB_WORK=$O/conns python $S/conns.py $X $Q --conns 2 --n 400 --ctx 65536 --set $s speculative=true dflash=true; done
        for r in 1 2; do for i in 0 1; do cmp $O/conns/plain-c2-r$r-$i.txt $O/conns/off-c2-r$r-$i.txt && echo "round $r reply $i: same text"; done; done;;
 pic)   AB_WORK=$O/pic python $S/picture.py $X $Q | cut -c1-400;;
 spill) AB_WORK=$O/iq3 python $S/ab.py $X $I ctx=131072 'kv_type="q8_0"' lookup=0 vram_limit_mb=6990 threads=12 --hold --same --temp 0 --turns 1 --n 100 --prompts python --tag first- >/dev/null 2>&1
        AB_WORK=$O/iq3 python $S/ab.py $X $I ctx=131072 'kv_type="q8_0"' lookup=0 vram_limit_mb=6990 threads=12 --hold --same --temp 0 --turns 1 --n 500 --prompts python,essay --tag t- --set plain=$F --set off=$F$Z | grep -v "      "; seen $O/iq3/t-plain-1.log;;
 flash) AB_WORK=$O/fn python $S/ab.py $X $FN ctx=131072 lookup=0 --hold --same --temp 0 --turns 1 --n 40 --prompts python --tag first- >/dev/null 2>&1
        AB_WORK=$O/fn python $S/ab.py $X $FN ctx=131072 lookup=0 --hold --same --temp 0 --turns 1 --n 250 --prompts python,essay --tag t- --set plain=$F --set off=$F$Z | grep -v "      "; seen $O/fn/t-plain-1.log;;
esac; done; echo "=== done $(date +%H:%M:%S)"
