#!/bin/bash
# the families whose exact answers are saved on this PC, against this code (every/bin)
export B=C:/dev/referee/every/bin BIN=C:/dev/referee/every/bin
cd /c/dev/referee
echo "== bolt"; bash nm-bolt/step.sh now-step | tail -1; bash nm-bolt/lens.sh now-lens | tail -1
echo "== gemma4"; R=/c/dev/tierlm-rebuild/rebuild/referee; for k in 26b e4b; do bash $R/gemma4-acc.sh $k $k/long.ids long.npy now | tail -1; done
echo "== super"; bash nm-super/run.sh step now-step | tail -1; bash nm-super/run.sh lens now-lens | tail -1
echo "== v4"; cd ds4-real; M=G:/Models/unsloth/DeepSeek-V4-Flash/UD-IQ3_XXS/DeepSeek-V4-Flash-UD-IQ3_XXS-00001-of-00004.gguf
env TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/ds4-real/note-now TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_HOT=live timeout 400 $B/tierlm-logits.exe $M --step @ids.txt > now.txt 2> now.err; echo rc=$?; EXACT=exact.bin ./plain_ref.exe $M ids.txt now.txt | tail -1
