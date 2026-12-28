#!/bin/sh
# gaps.sh SETS... : builds the server, then times the gaps with Qwen4 UD-Q4_K_M (greedy, experts held), in turns. 5080 PC paths; uses the graphics card.
# Example: TURNS=3 sh gaps.sh new=TIERLM_Q4X_GAPS=1 old=TIERLM_Q4X_GAPS=1,TIERLM_Q4X_LATE_PLE=0,TIERLM_Q4X_AHEAD=0
cd /c/dev/tierlm-rebuild
cmd //c "C:\\dev\\referee\\build-only.bat tierlm-server" > /c/dev/referee/build-gaps.txt 2>&1 || { grep -E 'error|FAILED' /c/dev/referee/build-gaps.txt | head -20; exit 1; }
cp build-release/tierlm-server.exe /c/dev/referee/full/tierlm-server-gaps.exe
export AB_WORK=C:/dev/referee/ab-gaps
python rebuild/referee/ab.py C:/dev/referee/full/tierlm-server-gaps.exe C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf lookup=6 vram_limit_mb=14500 --turns ${TURNS:-1} --temp 0 --hold --same --n 800 --prompts ${PROMPTS:-python,essay} $(for s in "$@"; do echo --set $s; done) 2>&1 | grep -E 'tok/s|loaded|same|DIFF|ERROR'
for s in "$@"; do n=${s%%=*}; echo "== $n"; grep -E 'q4x gaps|host gaps' $AB_WORK/$n-1.log | tail -${LINES_:-9} | cut -c10-; done
