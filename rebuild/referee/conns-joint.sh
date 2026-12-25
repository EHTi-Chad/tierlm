#!/bin/bash
# The one-pass prompt reader with several connections: Qwen3.6 (4 and 2) and Qwen4 (2), ggml's graph beside each. One start each, two rounds.
while tasklist | grep -qi tierlm-; do sleep 2; done
cd /c/dev/referee; export PYTHONIOENCODING=utf-8
H=TIERLM_LIVE_PER_LAYER=0,TIERLM_LEND_VRAM=0
q() { python /c/dev/tierlm-rebuild/rebuild/referee/conns.py C:/dev/referee/full/tierlm-server-joint.exe "$M" vram_limit_mb=14500 --n 100 --conns $1 --ctx $2 --set $3 2>&1 | grep -iE "round|LOAD|stopped|hot experts|at once|error|batcher|refused" | cut -c1-220; }
J=joint=TIERLM_OWN_CONNS=1,$H; G=ggmlB=TIERLM_OWN_CONNS=0,$H
echo "== Qwen3.6"; export AB_WORK=C:/dev/referee/conns-q36; M=lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf
q 4 32768 $J; q 4 32768 $G; q 2 65536 $J; q 2 65536 $G
echo "== Qwen4"; export AB_WORK=C:/dev/referee/conns-q4; M=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
q 2 65536 $J; q 2 65536 $G
echo "== finished $(date)"
