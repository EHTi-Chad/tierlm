# rule.sh TURNS PROMPTS TAG : guess counts by the whole reply's speed, and rounds of 32 checks: each alone, both, neither; the page's settings, sampling on
cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check
python rebuild/referee/ab.py C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf lookup=6 --seed --turns $1 --n 1500 --prompts $2 --tag $3- --set both --set old=TIERLM_DRAFT_COST_WHOLE=0,TIERLM_DFL_ROUND=8 --set whole=TIERLM_DFL_ROUND=8 --set round=TIERLM_DRAFT_COST_WHOLE=0
