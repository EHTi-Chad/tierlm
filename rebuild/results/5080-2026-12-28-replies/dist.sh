cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check; W=C:/dev/referee/faster
M=C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe
for p in human nico castle python essay; do rm -f $W/d-$p.txt; S="$S --set $p=TIERLM_SPEC_DIST=$W/d-$p.txt,TIERLM_Q4X_CARD_SAMPLING=0"; done
for p in human nico castle python essay; do python rebuild/referee/ab.py $X $M lookup=0 --turns 1 --n 1500 --prompts $p --tag d- --set $p=TIERLM_SPEC_DIST=$W/d-$p.txt,TIERLM_Q4X_CARD_SAMPLING=0 | grep -E 'tok/s,|ERROR|FAILED'; done
python $W/dist.py $W/d-human.txt $W/d-nico.txt $W/d-castle.txt $W/d-python.txt $W/d-essay.txt
