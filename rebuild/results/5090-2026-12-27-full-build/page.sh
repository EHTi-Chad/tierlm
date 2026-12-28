#!/bin/bash
# page.sh OUT: what drawing costs. This build's server, NVFP4, 256K, f16, DFlash 2 with 4 guesses; 0.9.14's page (every frame) and tonight's (28 a second), as large as the screen and minimized,
# against no page at all, in turns; Chad's C++ prompt, 10 seconds each. Opens browser windows on the screen. BROWSER: Chrome or Brave. Uses the graphics card.
D=C:/dev/tierlm-rebuild; W=C:/dev/referee/n1227; export NC_WORK=$W/page SECS=10 BROWSER="${BROWSER:-C:/Program Files/Google/Chrome/Application/chrome.exe}"
export PROMPT="Create a C++ class called human. It must have 20 properties and all of the required methods to make it a class. Please comment throughout it."; mkdir -p $NC_WORK
for w in ${PAGES:-old new old new}; do [ $w = old ] && { P=$W/src-0914/web; M=page1; } || { P=$D/web; M=page30; }
 rm -f $NC_WORK/server.log; ( cd $NC_WORK && exec $D/build-release/tierlm-server.exe --web $P --host 127.0.0.1 --port 8043 --settings $NC_WORK/settings.json --models G:/Models >> $NC_WORK/server.log 2>&1 ) & S=$!
 for i in $(seq 60); do curl -s -m 2 http://127.0.0.1:8043/api/info >/dev/null && break; sleep .5; done; echo "== $w page"
 curl -s -m 300 -H 'Content-Type: application/json' -d '{"model":"nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf","device":"auto","ctx":262144,"kv_type":"f16","batch":0,"flash_attn":true,"threads":16,"speculative":true,"dflash":true,"draft_max":4,"lookup":-1,"split_mode":"auto","settings_v":2,"connections":1,"hot_experts":false,"live_experts":false,"thinking":false,"temperature":1,"top_k":20,"top_p":0.95,"min_p":0.05,"repeat_penalty":1}' http://127.0.0.1:8043/api/load | cut -c1-40; echo
 node $D/rebuild/referee/page-speed.mjs api $M+max hidden api $M+max hidden 2>&1 | cut -c1-260
 kill $S; wait $S 2>/dev/null; sleep 2; done
