#!/bin/bash
cd /c/dev/referee/n1227/tester; X=C:/dev/referee/n1227/cand/tierlm-server.exe; LG=C:/dev/referee/n1227/cand/tierlm-logits.exe
OFF="TIERLM_Q4X_PREFILL_UNPACK=0 TIERLM_Q4X_PREFILL_NV4=0 TIERLM_Q4X_NORM_WIDE=0 TIERLM_HOT_EVEN=0"
# HOT_EVEN alone, 8 GB, 128K, DFlash 4 on; pass 1 nothing learned, pass 2 with what pass 1 learned (same folder)
for pass in 1 2; do for m in nvfp4 q4-iq3 q4-xl; do for d in off1 on1 on2 off2; do V=A=1; [ ${d%?} = off ] && V=TIERLM_HOT_EVEN=0
 echo "[g8 $pass $d]"; env $V python C:/dev/tierlm-rebuild/rebuild/referee/every-model.py C:/dev/referee/n1227/tester/g8-$d $X $m:live_experts=true,vram_limit_mb=8000; done; done; done
# NVFP4 prompts, 49 lengths against its own word by word
NOSTEP=1 SETS="off nv4" bash acc.sh nvfp4-49 nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf C:/dev/referee/n1227/acc-nvfp4/ids $(seq -s, 100 100 4900)
# Moonlight's prompt speed (8K limit: every-model skips its long prompts)
for i in 1 2; do for s in off on; do V=A=1; [ $s = off ] && V="$OFF"; echo "moon $s"; env $V TIERLM_CTX=8192 TIERLM_VRAM_NOTE=$PWD/note-moon-$s TIERLM_PROMPT_REPEAT=3 TIERLM_PROMPT_LENS=512,2048,7000 $LG G:/Models/mmnga/Moonlight-16B-A3B-Instruct/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf @C:/dev/referee/n1227/st/ids 2>&1 >/dev/null | grep -E "^time: again|error" | cut -c1-150; done; done
echo EXTRADONE
