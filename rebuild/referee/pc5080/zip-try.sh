#!/bin/bash
# zip-try.sh ZIP OUT [NAME ...]: a release zip unpacked and its own program run with the 5080 PC's models, one at a time (128K or the model's limit, f16, as the page loads them), through
# small-card.py: prompts of about 300 to 10,000 tokens with a hidden code, a code and an essay reply. Then a picture, and the processor held to AVX2. Uses the graphics card.
Z="$1"; O="$2"; shift 2; R="$(cd "$(dirname "$0")/../../.." && pwd -W)"; mkdir -p "$O"
[ -e "$O/zip/tierlm-server.exe" ] || powershell -NoProfile -Command "Expand-Archive -Path '$Z' -DestinationPath '$O/zip'"
X="$O/zip/tierlm-server.exe"; D=C:/dev/models; T=C:/tierlm/models
m(){ n=$1; export MODELS=$2; shift 2; [ -n "$ONLY" ] && ! grep -qw "$n" <<<"$ONLY" && return; timeout 900 python "$R/rebuild/referee/small-card.py" "$O/$n" "$X" prompts "$@" > "$O/$n.out" 2>&1; echo "$n: $(grep -m1 '^{' "$O/$n.out" | cut -c1-400)"; }
ONLY="$*"
m llama3b $D Llama-3.2-3B-Instruct-Q8_0.gguf
m gemma4b $D gemma-3-4b-it-Q8_0.gguf
m qwen25 $D qwen2.5-3b-instruct-q8_0.gguf 'ctx=32768'
m qwen3 $D Qwen3-4B-Q8_0.gguf 'ctx=40960'
m olmoe $D OLMoE-1B-7B-0125-Instruct-Q4_K_M.gguf 'ctx=4096'
m q38-9b $T empero-ai/Qwen3.8-9B-Distill-GGUF/Qwen3.8-9B-Q8_0.gguf
m glm $D GLM-4.7-Flash-Q4_K_M.gguf
m gemma27 $D gemma-3-27b-it-Q4_K_M.gguf
m ink $D Inkling-2-Mini-UD-Q8_K_XL.gguf
m qwen36 $T lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf
m q4-avx2 $T unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf live_experts=false hot_experts=true TLM_CPU_LEVEL=1
m nvfp4 $T nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf
m nemochonk $T unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
m coder $D Qwen3-Coder-Next-Q4_K_M.gguf
[ -z "$ONLY" ] || grep -qw picture <<<"$ONLY" && { AB_WORK="$O/pic" python "$R/rebuild/referee/picture.py" "$X" $T/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q8_0.gguf > "$O/picture.out" 2>&1; echo "picture: $(tail -4 "$O/picture.out" | cut -c1-300)"; }
