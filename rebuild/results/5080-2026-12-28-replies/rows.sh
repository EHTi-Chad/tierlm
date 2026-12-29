# rows.sh : the model's own chances at the varied words, with guesses checked and with none checked (the same load), then the words against their chances
cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check; W=C:/dev/referee/faster; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe; M=C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf
rm -f $W/r-on.txt $W/r-off.txt
python rebuild/referee/chances.py $X $M --n 60 --temp 1.6 --set on=TIERLM_SPEC_ROWS=$W/r-on.txt,TIERLM_Q4X_CARD_SAMPLING=0 --set off=TIERLM_SPEC_ROWS=$W/r-off.txt,TIERLM_Q4X_CARD_SAMPLING=0,TIERLM_SPEC_OFF=1 --ask "thing|At the bottom of the drawer she found a small|an adjective or object" --ask "color|The door of the little house by the river was painted|an unusual colour"
python rebuild/referee/rows.py $W/r-on.txt $W/r-off.txt
