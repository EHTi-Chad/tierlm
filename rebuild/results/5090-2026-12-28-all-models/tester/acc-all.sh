#!/bin/bash
cd /c/dev/referee/n1227/tester; R=C:/dev/referee; L12=17,33,48,65,100,129,160,193,224,250,275,290; LL=17,48,100,200,300,500,800,1200,1800,2500,3300,4000
for d in coder14 gemma3-12 q38-q6 qwen36; do cut -d' ' -f1-4100 $R/n1227/u8/$d/ids > ex/i4100-$d; done
a(){ SETS="$S" bash acc.sh "$@"; }
G=unsloth/Gemma-4-26B-A4B-it/gemma-4-26B-A4B-it-UD-Q4_K_M.gguf; E=unsloth/Gemma-4-E4B-it/gemma-4-E4B-it-Q4_K_M.gguf; GL=17,48,100,160,224,300,400,500,700,900,1150,1399
S="off unp on"
a g26 $G $R/gemma4-data/ids.txt -; python score.py g26 $R/gemma4-data/26b/ref.npy
a g26long $G $R/gemma4-data/26b/long.ids $GL; python score.py g26long $R/gemma4-data/26b/long.npy
a e4b $E $R/gemma4-data/ids.txt -; python score.py e4b $R/gemma4-data/e4b/ref.npy
a e4blong $E $R/gemma4-data/e4b/long.ids $GL; python score.py e4blong $R/gemma4-data/e4b/long.npy
a bolt nvidia/Nemotron-3.5-Bolt-74B-A9B-24GB/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf $R/nm-bolt/ids.txt $L12; python score.py bolt $R/nm-bolt/exact.bin
a moon mmnga/Moonlight-16B-A3B-Instruct/Moonlight-16B-A3B-Instruct-Q4_K_M.gguf $R/sn/im $L12; python score.py moon $R/sn/em
a snq8 SenseNova/SenseNova-Loop-9B/SenseNova-Loop-9B-Q8_0.gguf $R/sn/i600 17,48,100,160,224,300,350,400,500,600,700,749; python score.py snq8 $R/sn/e600
a snbf16 SenseNova/SenseNova-Loop-9B/SenseNova-Loop-9B-BF16.gguf $R/sn/i160 17,48,100,129,160; python score.py snbf16 $R/sn/eb160
a ink unsloth/Inkling-2-Mini/Inkling-2-Mini-UD-Q8_K_XL.gguf $R/sn/ii $L12; python score.py ink $R/sn/ei
a q38q6x unsloth/Qwen3.8-27B/Qwen3.8-27B-Q6_K.gguf $R/sn/i160 17,48,100,129,160; python score.py q38q6x $R/sn/eq386
a coder14 Qwen/Qwen2.5-Coder-14B-Instruct/Qwen2.5-Coder-14B-Instruct-Q6_K.gguf ex/i4100-coder14 $LL; python score.py coder14
[ -s ex/coder14.bin ] && python score.py coder14 ex/coder14.bin 200
a gemma3 unsloth/Gemma-3-12b-it/gemma-3-12b-it-Q4_K_M.gguf ex/i4100-gemma3-12 $LL; python score.py gemma3
a q38q6 unsloth/Qwen3.8-27B/Qwen3.8-27B-Q6_K.gguf ex/i4100-q38-q6 $LL; python score.py q38q6
a qwen36 Qwen/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-Q4_K_M.gguf ex/i4100-qwen36 $LL; python score.py qwen36
S="off unp nv4 on"; a nvfp4 nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf $R/n1227/acc-nvfp4/ids 17,48,100,200,300,500,800,1200,1800,2500,3700,4500; python score.py nvfp4
S="off even on"
a super nvidia/Nemotron-3.5-Super-VL-120B-A12B/Q4_K_M/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Q4_K_M-00001-of-00002.gguf $R/nm-super/ids.txt $L12 TIERLM_HOT=live; python score.py super $R/nm-super/exact.bin
a v4 unsloth/DeepSeek-V4-Flash/UD-IQ3_XXS/DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf $R/ds4-real/ids.txt $L12 TIERLM_HOT=live TIERLM_D4_PREFILL=1; python score.py v4 $R/ds4-real/exact.bin
echo ALLDONE
