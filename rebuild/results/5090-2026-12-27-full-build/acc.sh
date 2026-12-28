#!/bin/bash
# acc.sh: Qwen4's three files on the full build and on 0.9.14, no guessing, 8K context: a text word by word (4,916 tokens), and its first n tokens read as a prompt (24 lengths). Uses the graphics card.
W=/c/dev/referee/n1227; Q=C:/dev/referee/qwen4-data; NEW=C:/dev/tierlm-rebuild/build-release/tierlm-logits.exe; OLD=$W/src-0914/build/tierlm-logits.exe
export TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_DFLASH=0 TIERLM_MTP=0 TIERLM_SHOW_PLACEMENT=1
for f in ${FILES:-q4kxl iq3xxs nvfp4}; do case $f in nvfp4) M=G:/Models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf;; q4kxl) M=G:/Models/unsloth/Qwen4-35B-A3B/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf;;
 iq3xxs) M=G:/Models/unsloth/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf;; esac
 d=$W/acc-$f; mkdir -p $d; cd $d; tr -s ' \n' ' ' < $Q/acc-$f/ids.txt | sed 's/^ //;s/ $//' > ids; cp $Q/acc-$f/lg-new.txt dec22-step.txt
 for b in new old; do L=$NEW; [ $b = old ] && L=$OLD
  $L "$M" --step @ids > $b-step.txt 2> $b-step.err; echo "$f $b step rc $? $(wc -l < $b-step.txt)"
  TIERLM_PROMPT_LENS=33,100,200,300,512,700,1000,1024,1500,2048,2100,2300,2500,2700,2900,3100,3300,3500,3700,3900,4096,4200,4500,4900 $L "$M" @ids > $b-prompt.txt 2> $b-prompt.err; echo "$f $b prompt rc $? $(wc -l < $b-prompt.txt)"
 done; grep -hE "experts, VRAM|engine:|error|refus|isn't read" new-*.err old-*.err | sort | uniq -c | cut -c1-200; python "$OLDPWD/../acc.py" 2>/dev/null || python C:/dev/tierlm-rebuild/rebuild/results/5090-2026-12-27-full-build/acc.py; done
