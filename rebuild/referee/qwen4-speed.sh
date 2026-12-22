#!/bin/bash
# qwen4-speed.sh FILE SETUP ENGINE PROMPTS [TOKENS] [key=json ...]: Qwen4's timed replies through the API (nemochonk/nc.py, port 8043),
# DFlash 2, sampling on. Uses the graphics card: ask Chad first.
#   FILE    xxs (UD-IQ3_XXS), s (IQ3_S), q8 (UD-Q8_K_XL, 62 GB), nvfp4; Qwen3.8 Flash-Next: fn3 (UD-IQ3_XXS, 84 GB),
#           fn4 (Q4_K_M, 119 GB; more than this PC's VRAM and RAM together). DFlash 2 is Qwen4-35B's: pass dflash=false for these
#   SETUP   card (all of the 5090, 256K), big (all of it, 64K, the rest in RAM or on the SSD), 16 (15.3 GB of it, 64K, the rest in RAM), pc5080 (the same with 32 GB of RAM locked away
#           by nemochonk/ballast.py, so about 24 GB are free: VRAM, RAM and SSD)
#   ENGINE  new, old      PROMPTS  human,nico,castle,python,essay      key=json: more of nc.py's load settings (dflash=false ...)
# Every start uses the same learned experts: a copy kept beside the data the first time (usage-start-FILE; none yet: a new PC's).
# EXE, ENVS: another server, more switches.
set -e
D="$(cd "$(dirname "$0")" && pwd -W)"; NC=$D/nemochonk/nc.py; W=C:/dev/referee/qwen4-data
case $1 in xxs) M=unsloth/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf;;
 s) M=ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf;;
 q8) M=unsloth/Qwen4-35B-A3B/UD-Q8_K_XL/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf;;
 fn3) M=unsloth/Qwen3.8-Flash-Next/UD-IQ3_XXS/Qwen3.8-Flash-Next-UD-IQ3_XXS-00001-of-00004.gguf;;
 fn4) M=unsloth/Qwen3.8-Flash-Next/Q4_K_M/Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf;;
 nvfp4) M=nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf;; *) sed -n 2,13p "$0"; exit 1;; esac
export NC_WORK=$W/work-speed-$1; mkdir -p "$NC_WORK"
U=$NC_WORK/tierlm-usage; B=$W/usage-start-$1
rm -rf "$U"; [ -d "$B" ] && cp -r "$B" "$U"
L="ctx=65536 vram_limit_mb=15300"; P=
case $2 in card) L="ctx=262144";; big) L="ctx=65536";; 16) ;; pc5080) P=TIERLM_TEST_PC_RAM_MB=31700,24000;; *) exit 1;; esac
E=TIERLM_ENGINE=2; V=true; [ "$3" = old ] && { E=TIERLM_ENGINE=0; V=false; }
PR=$4; N=${5:-2048}; shift $(( $# < 5 ? $# : 5 ))
echo "== $M $2, $V"; n0=$(wc -l < $NC_WORK/server.log 2>/dev/null || echo 0)
python $NC start ${EXE:-C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-server.exe} $E $P $ENVS
trap 'python $NC stop' EXIT
python $NC load "model=\"$M\"" $L min_p=0.05 top_k=20 top_p=0.95 speculative=true dflash=true draft_max=4 lookup=-1 engine_v2=$V engine_v2_drafter=$V "$@"
python $NC run $PR $N
tail -n +$((n0+1)) $NC_WORK/server.log | grep -E 'engine:|reply:|RAM|SSD|error|lent|MB of the card free' | cut -c1-230 | tail -40
