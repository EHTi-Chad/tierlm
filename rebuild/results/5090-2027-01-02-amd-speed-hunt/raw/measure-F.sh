# F2: the model's own guesses on and off; F1: the word table on the card (TIERLM_EMBD_VRAM=1) or in RAM. Built-in Radeon, 128K f16, greedy, essay, 120 tokens, two turns where quick.
export MODELS=G:/Models PYTHONIOENCODING=utf-8 PATH="/c/rocm-sdk/Lib/site-packages/_rocm_sdk_core/bin:$PATH"
AB=C:/dev/tierlm-rebuild/rebuild/referee/ab.py; EXE=C:/dev/tierlm-rebuild/build-amd-igpu/tierlm-server.exe; O=C:/dev/referee/amd-hunt/mF
one() { n=$1; f=$2; shift 2; mkdir -p $O/$n; echo "=== $n $*"; AB_WORK=$O/$n timeout 1500 python $AB $EXE "$f" "$@" --temp 0 --prompts essay --n 120 2>&1 | grep -aE "tok/s|FAILED|ERROR|stopped|table"; grep -ahE "reply: [0-9]+ tokens|word table" $O/$n/*.log | cut -c1-230; }
SN=SenseNova/SenseNova-Loop-9B/SenseNova-Loop-9B-Q8_0.gguf; Q38=unsloth/Qwen3.8-27B/Qwen3.8-27B-Q3_K_S.gguf
one f1-sn $SN --set ram --set card=TIERLM_EMBD_VRAM=1 --turns 2
one f1-q38 $Q38 --set ram --set card=TIERLM_EMBD_VRAM=1
for m in "qwen36 Qwen/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q4_K_M.gguf" "inkling2 unsloth/Inkling-2-Mini/Inkling-2-Mini-UD-Q8_K_XL.gguf" "oss120 openai/gpt-oss-120b/MXFP4/gpt-oss-120b-MXFP4-00001-of-00002.gguf" "v4 unsloth/DeepSeek-V4-Flash/UD-IQ3_XXS/DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf"; do set -- $m
  one f2-$1-off $2 speculative=false dflash=false --set off; one f2-$1-on $2 --set on; one f2-$1-off2 $2 speculative=false dflash=false --set off; done
echo F-MEASURED
