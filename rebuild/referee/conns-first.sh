#!/bin/bash
# conns-first.sh EXE q36|q4 CONNS SET...: the first word with several connections; SET as conns.py's --set (NAME=TIERLM_X=0,...). Prints the first words, speeds and the reader's own lines.
while tasklist | grep -qi tierlm-; do sleep 2; done
X=$1; W=$2; C=$3; shift 3; cd /c/dev/referee; export PYTHONIOENCODING=utf-8 AB_WORK=C:/dev/referee/conns-$W
case $W in q36) M=lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf;; q4) M=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf;; esac
for s in "$@"; do
  echo "== $W, $C connections, $s"
  python /c/dev/tierlm-rebuild/rebuild/referee/conns.py "$X" "$M" vram_limit_mb=14500 --n ${N:-100} --rounds ${R:-3} --conns $C --ctx $((131072/C)) --set $s,TIERLM_LIVE_PER_LAYER=0,TIERLM_LEND_VRAM=0 2>&1 | grep -E "round|LOAD|stopped|ERROR" | cut -c1-200
  grep -F "[prefill]" conns-$W/${s%%=*}-c$C.log | grep -E "tokens:|GB of" | cut -c11-420
done
