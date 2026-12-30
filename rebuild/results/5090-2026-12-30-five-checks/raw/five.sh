# the five checks before 0.9.17: the zip's program (new) beside 0.9.16's (old), one job at a time
cd /c/dev/tierlm-rebuild; O=C:/dev/referee/five; N=C:/dev/referee/zip17/t/tierlm-server.exe; V=$O/v16/tierlm-server.exe; export MODELS=G:/Models; S=rebuild/referee; F=TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0
Q=nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf; I=unsloth/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf
flt() { grep -vE "^      " | cut -c1-230; }
cmp $N dist/tierlm-0.9.17-windows/tierlm-server.exe && echo "new = the zip's program"
for s in "$@"; do echo "=== $s $(date +%H:%M:%S)"; case $s in
 qwen4) AB_WORK=$O/q4 python $S/ab.py $N $MODELS/$Q ctx=262144 lookup=0 --hold --same --temp 0 --n 60 --prompts sum --tag first- --set none=$F >/dev/null 2>&1
        AB_WORK=$O/q4 python $S/ab.py $N $MODELS/$Q ctx=262144 lookup=0 --hold --same --temp 0 --turns 2 --n 900 --prompts python,human,essay,long --set new=$F --set old=EXE=$V,$F 2>&1 | flt;;
 tuner) rm -rf $O/tuner; python $S/small-card.py $O/tuner $N tune $I ctx=131072 'kv_type="q8_0"' vram_limit_mb=6990 2>&1 | tail -4 | cut -c1-300; echo "-- now 16-bit"; python $S/small-card.py $O/tuner $N tune $I ctx=131072 'kv_type="f16"' vram_limit_mb=6990 2>&1 | tail -4 | cut -c1-300
        python $S/small-card.py $O/tuner $N prompts $I ctx=131072 'kv_type="f16"' vram_limit_mb=6990 2>&1 | tail -6 | cut -c1-300;;
 nemo)  AB_WORK=$O/nc python $S/ab.py $N $MODELS/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf speculative=false dflash=false lookup=0 --temp 0 --turns 1 --n 400 --prompts sum,python,long,essay --set new --set old=EXE=$V 2>&1 | flt;;
 flash) AB_WORK=$O/fn python $S/ab.py $N $MODELS/unsloth/Qwen3.8-Flash-Next/Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf --temp 0 --turns 1 --n 300 --prompts sum,python,long --set new --set old=EXE=$V 2>&1 | flt; grep -iE "SSD|RAM pool" $O/fn/new-1.log | head -3 | cut -c1-220;;
 qwen36) AB_WORK=$O/q36 python $S/ab.py $N $MODELS/Qwen/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q4_K_M.gguf speculative=false dflash=false lookup=0 --temp 0 --same --turns 2 --n 600 --prompts sum,python,long --set new --set old=EXE=$V 2>&1 | flt;;
esac; done; echo "=== done $(date +%H:%M:%S)"
