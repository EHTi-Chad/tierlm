#!/bin/bash
# qwen4-acc.sh MODEL.gguf OUTDIR SETUP...: Qwen4's word-by-word predictions on nemochonk/text.txt, scored by nemochonk/nll.py.
# Setups: old, new (all on the card); old16, new16 (the card limited to 15.3 GB: the busiest experts in VRAM, the rest in RAM);
# oldbig, newbig: the whole card, the busiest experts in VRAM, the rest in RAM;
# bigpool: the whole card and this PC's own RAM pool, the rest from the drive (a file bigger than VRAM and RAM together);
# pool: 15.3 GB of VRAM and a RAM pool of POOL_MB (12,000), the rest of the experts read from the drive as picked.
# The new engine's switches as in the preview's start file. LG: the tierlm-logits.exe to test. Uses the graphics card.
D="$(cd "$(dirname "$0")" && pwd -W)"; M="$1"; mkdir -p "$2"; cd "$2" || exit 1; shift 2
LG=${LG:-C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-logits.exe}
[ -s ids.txt ] || TIERLM_TEXT=$D/nemochonk/text.txt TIERLM_IDS_ONLY=1 $LG "$M" --step 1 2>/dev/null > ids.txt
export TIERLM_Q4X_HC_READ=1 TIERLM_Q4X_EXP2=1 TIERLM_Q4X_ROUTER2=1 TIERLM_Q4X_DENSE2=1 TIERLM_Q4X_Q8S=0
export TIERLM_CTX=8192 TIERLM_STEP_TOP=40 TIERLM_SHOW_PLACEMENT=1 TIERLM_BF16_Q8=1 TIERLM_DFLASH=0 TIERLM_MTP=0
lg(){ n=$1; shift; env "$@" $LG "$M" --step $(cat ids.txt) > lg-$n.txt 2> lg-$n.err; echo "$n rc=$? lines $(wc -l < lg-$n.txt)"; grep -E 'engine:|RAM pool|experts, VRAM|error' lg-$n.err | head -5 | cut -c1-230; }
for a in "$@"; do case $a in
 old) lg old TIERLM_ENGINE=0;; new) lg new TIERLM_ENGINE=2;;
 old16) lg old16 TIERLM_ENGINE=0 TIERLM_HOT=1 TIERLM_SPLIT=experts TIERLM_VRAM_MB=15300;;
 new16) lg new16 TIERLM_ENGINE=2 TIERLM_HOT=1 TIERLM_SPLIT=experts TIERLM_VRAM_MB=15300;;
 oldbig) lg old TIERLM_ENGINE=0 TIERLM_HOT=1 TIERLM_SPLIT=experts;;
 newbig) lg newbig TIERLM_ENGINE=2 TIERLM_HOT=1 TIERLM_SPLIT=experts;;
 bigpool) lg bigpool TIERLM_ENGINE=2 TIERLM_HOT=live TIERLM_SPLIT=experts;;
 pool) lg pool TIERLM_ENGINE=2 TIERLM_HOT=live TIERLM_SPLIT=experts TIERLM_VRAM_MB=15300 TIERLM_TEST_PC_RAM_MB=31700,24000 TIERLM_RAM_POOL_MB=${POOL_MB:-12000};;
esac; done
python "$D/nemochonk/nll.py"
