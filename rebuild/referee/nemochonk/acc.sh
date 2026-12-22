#!/bin/bash
# acc.sh new|old|pool ... : word-by-word predictions on text.txt (4,654 tokens in NemoChonk's tokenizer), then nll.py scores
# them. new / old: the engines with a made-up set of busy experts in VRAM; pool: the 5080 PC imitated (ballast.py 29 first).
# About 3 to 4 minutes each. Uses the graphics card: ask Chad first. LG: the tierlm-logits.exe to test.
D="$(cd "$(dirname "$0")" && pwd -W)"; W=C:/dev/referee/nemochonk-data; cd $W
LG=${LG:-C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe}
M="G:/Models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf"
[ -f ids.txt ] || TIERLM_TEXT=$D/text.txt TIERLM_IDS_ONLY=1 $LG "$M" --step 1 2>/dev/null > ids.txt
export TIERLM_Q4X_DENSE2=1 TIERLM_CTX=8192 TIERLM_STEP_TOP=40 TIERLM_HOT=1 TIERLM_SPLIT=experts TIERLM_SHOW_PLACEMENT=1 TIERLM_BF16_Q8=1
lg(){ n=$1; shift; env "$@" $LG "$M" --step $(cat ids.txt) > lg-$n.txt 2> lg-$n.err; echo "$n rc=$? lines $(wc -l < lg-$n.txt)"; grep -E 'engine:|RAM pool|error' lg-$n.err | head -4 | cut -c1-190; }
for a in "$@"; do case $a in
 new) lg new TIERLM_ENGINE=2;; old) lg old TIERLM_ENGINE=0;;
 pool) lg pool TIERLM_ENGINE=2 TIERLM_HOT=live TIERLM_VRAM_MB=15300 TIERLM_TEST_PC_RAM_MB=31700,24000;;
esac; done
python $D/nll.py
