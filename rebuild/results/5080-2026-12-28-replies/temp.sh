# temp.sh TURNS : guesses drawn at 0.4 (new) and 1 (old) of the temperature, the page's settings, sampling on, the same learned experts at each start
cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check
python rebuild/referee/ab.py C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf lookup=6 --seed --turns $1 --n 1500 --prompts human,nico,castle,python,essay --tag t- --set new --set old=TIERLM_DFL_TEMP=1
