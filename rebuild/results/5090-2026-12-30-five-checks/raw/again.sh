cd /c/dev/tierlm-rebuild; O=C:/dev/referee/five; N=C:/dev/referee/zip17/t/tierlm-server.exe; V=$O/v16/tierlm-server.exe; export MODELS=G:/Models; S=rebuild/referee
echo "=== nemo, equal starts $(date +%H:%M:%S)"
AB_WORK=$O/nc python $S/ab.py $N $MODELS/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf speculative=false dflash=false lookup=0 --seed --temp 0 --turns 2 --n 400 --prompts sum,python,long,essay --tag s- --set new --set old=EXE=$V 2>&1 | grep -vE "^      " | cut -c1-200
echo "=== flash, equal starts $(date +%H:%M:%S)"
AB_WORK=$O/fn python $S/ab.py $N $MODELS/unsloth/Qwen3.8-Flash-Next/Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf --seed --temp 0 --turns 2 --n 300 --prompts sum,python,long --tag s- --set old=EXE=$V --set new 2>&1 | grep -vE "^      " | cut -c1-200
echo "=== done $(date +%H:%M:%S)"
