#!/bin/bash
# iq3-speed.sh OUTDIR KV ROUND SIZE...: prompt and reply speed of Qwen4 UD-IQ3_XXS on a made-believe 8 GB card (uses the graphics card), through small-card.py.
# SIZE: 0 = prompts 16 at a time (as before), else tokens at once (TIERLM_Q4X_PREFILL_MAX). KV: f16, q4_0. One start each, in the order given: turn the order round
# for the next ROUND. EXE, MODELS, FILE, VRAM (7150): other than the 5080 PC's.
mkdir -p "$1"; R="$(cd "$(dirname "$0")/../.." && pwd -W)"; O="$1"; KV="$2"; N="$3"; shift 3
export MODELS=${MODELS:-C:/dev/models}; EXE=${EXE:-$R/build-release/tierlm-server.exe}
FILE=${FILE:-Qwen4-IQ3/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
for z in "$@"; do
  sw=(); [ "$z" != 0 ] && sw=(TIERLM_Q4X_PREFILL_IQ=1 TIERLM_Q4X_PREFILL_MAX=$z)
  python "$R/rebuild/referee/small-card.py" "$O/$KV-$z-$N" "$EXE" prompts "$FILE" vram_limit_mb=${VRAM:-7150} TIERLM_TEST_PC_RAM_MB=32140,25080 "kv_type=\"$KV\"" "${sw[@]}" > "$O/$KV-$z-$N.out" 2>&1
  python - "$O/$KV-$z-$N.out" <<'P'
import json,sys
L=open(sys.argv[1],encoding='utf-8',errors='replace').read().splitlines();r=[json.loads(x) for x in L if x.startswith('{')]
if not r:print(sys.argv[1],'NO RESULT',L[-3:]);sys.exit()
r=r[0];print('%-14s load %3s s | prompts %s | code %s essay %s | left %s %s'%(r['run'],r.get('load_s'),' '.join('%s:%s%s'%(a,b,'' if ok else ' WRONG') for a,b,ok in r.get('prompts',[])),r.get('code'),r.get('essay'),r['left_mb'],r.get('error','')),flush=True)
P
done
