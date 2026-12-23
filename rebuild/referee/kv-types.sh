#!/bin/bash
# kv-types.sh [TYPE ...]: Qwen4 (UD-IQ3_XXS) on the new engine with each KV cache type (f32 f16 q8_0 q5_0 q4_0): kv-types.py checks that what the
# first attention layer (3; no layer before it reads the cache) stored is the f32 run's numbers in that type's rounding, byte for byte,
# and scores the predictions. Run f32 first. Words: the first WORDS (3,000) of nemochonk/text.txt. Uses the graphics card.
# Another model: M=its file and W=a folder of its own (Qwen3.6: layer 3 is its first attention layer too).
D="$(cd "$(dirname "$0")" && pwd -W)"; W=${W:-C:/dev/referee/qwen4-data/kv}; mkdir -p $W; cd $W || exit 1
LG=${LG:-C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe}; M=${M:-G:/Models/unsloth/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf}
[ -s all.txt ] || TIERLM_TEXT=$D/nemochonk/text.txt TIERLM_IDS_ONLY=1 $LG "$M" --step 1 2>/dev/null > all.txt
tr -s ' \r\n' '\n' < all.txt | grep . | head -${WORDS:-3000} > ids.txt
export TIERLM_ENGINE=2 TIERLM_Q4X_HC_READ=1 TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0
export TIERLM_CTX=8192 TIERLM_STEP_TOP=40 TIERLM_BF16_Q8=1 TIERLM_DFLASH=0 TIERLM_MTP=0
for t in ${@:-f32 f16 q8_0 q5_0 q4_0}; do mkdir -p $t; TIERLM_KV_TYPE=$t TIERLM_SAVE_AT=300 TIERLM_SAVE_DIR=$W/$t $LG "$M" --step @$W/ids.txt > $t.txt 2> $t.err
 echo "$t rc=$? words $(wc -l < $t.txt) $(grep -oE 'engine: (replies run|not used)[^;]*' $t.err | head -1)"; done
W=$W python "$D/kv-types.py"
