# prof.sh q4|nv : one load, all timers on (read the split between parts, not the speed; the plain speed comes from base.sh)
cd /c/dev/tierlm-rebuild; export AB_WORK=C:/dev/referee/ab-check
case $1 in q4) M=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf;; nv) M=C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf;; *) exit 1;; esac
python rebuild/referee/ab.py C:/dev/referee/full/tierlm-server-0b0f7ef.exe $M lookup=6 --turns 1 --n 500 --prompts human,essay --tag p$1- --set prof=TIERLM_Q4X_PROF=32,TIERLM_Q4X_GAPS=1,TIERLM_Q4X_DFL_PROF=2
