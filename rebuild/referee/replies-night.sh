# replies-night.sh STEP...: Qwen4's reply switches on the RTX 5090, one step after another (rebuild/plan/replies-prep.md, "The night"). Uses the graphics card: nothing else on it.
#   check  a short start: does the program run, and are the new paths really used (log lines)?       table  where a check's time goes (stage timer; its speeds don't count)
#   old    the switches that were there before           one    each new switch alone                  odd    the two that were slower or no faster on the RTX 5080
#   narrow every new switch at checks of 1 to 8 words (a guess floor of 0.5: the other greedy steps check 8 words nearly always)
#   five   the good ones together                        talk   sampled chats with a hidden code: the async commit crashed on this card once
#   code   12 sampled code replies a side: tok/s         prompt a long prompt with a hidden code, off and on
# Folders (environment): EXE, MODEL, MODELS, OUT, CTX, VRAM (a limit in MB; 0: none). Greedy steps: the text must be the same in every set, or the speeds mean nothing.
R=$(cd "$(dirname "$0")/../.." && (pwd -W 2>/dev/null || pwd))
export EXE=${EXE:-$R/build-gate-cu12.9/tierlm-server.exe} MODELS=${MODELS:-G:/Models} CTX=${CTX:-262144} VRAM=${VRAM:-0} OUT=${OUT:-C:/dev/referee/replies-night}
export MODEL=${MODEL:-$MODELS/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf} AB_WORK=$OUT/ab TALK_WORK=$OUT/talk; mkdir -p $AB_WORK $TALK_WORK
[ -f "$EXE" ] && [ -f "$MODEL" ] || { echo "not found: $EXE or $MODEL"; exit 1; }
F=TIERLM_DRAFT_COST=0,TIERLM_DRAFT_ADAPT=0
G=TIERLM_Q4X_GDN_ONE=1 P=TIERLM_Q4X_PLAN_FAST=1 A=TIERLM_Q4X_COMMIT_ASYNC=1 T=TIERLM_Q4X_TAPS_ONE=1 B=TIERLM_Q4X_DFL_BESIDE=1; FIVE=$G,$P,$A,$T,$B
ab() { t=$1 turns=$2 n=$3 pr=$4 temp=$5 lk=$6; shift 6; s=(); for x in "$@"; do s+=(--set "$x"); done
  same=(); [ $temp = 0 ] && same=(--hold --same)
  [ -n "$SPEC" ] && same+=(--spec "$SPEC")
  python "$R/rebuild/referee/ab.py" "$EXE" "$MODEL" ctx=$CTX lookup=$lk vram_limit_mb=$VRAM $KV "${same[@]}" --temp $temp --turns $turns --n $n --prompts $pr --tag $t- "${s[@]}" 2>&1 | tee $OUT/$t.txt; }
seen() { echo "-- log lines of $1:"; grep -hE "asked for, not used|TIERLM_Q4X_(GDN_ONE|PLAN_FAST|COMMIT_ASYNC|TAPS_ONE|DFL_BESIDE|ATTN_ONE|EX_HALF)|queued behind" $AB_WORK/$1-*.log | cut -c10-230 | sort | uniq -c; }
# (a new folder: one start thrown away, so that every start after it begins from the same learned experts; without it the first set's text can differ for that reason alone)
[ -d $AB_WORK/tierlm-usage ] || { echo "=== first start, thrown away"; ab first 1 300 python 0 0 none=$F > /dev/null; }
for step in "$@"; do echo "=== $step $(date +%H:%M:%S)"; case $step in
  check)  ab check 1 200 python 0 0 off=$F,TIERLM_Q4X_MEM_LOG=1 five=$F,$FIVE,TIERLM_Q4X_MEM_LOG=1; seen check; echo '-- card memory, last lines:'; for s in off five; do echo "$s: $(grep -iE 'free' $AB_WORK/check-$s-1.log | tail -1 | cut -c1-200)"; done;;
  table)  ab table 1 900 python 0 0 off=$F,TIERLM_Q4X_PROF=32 five=$F,$FIVE,TIERLM_Q4X_PROF=32; ab gaps 1 900 python 0 0 off=$F,TIERLM_Q4X_GAPS=1,TIERLM_DRAFT_COST_LOG=1; echo "the tables are in $AB_WORK/table-*.log and gaps-*.log";;
  old)    ab old 2 900 python,human,essay 0 0 off=$F gdn1=$F,TIERLM_Q4X_GDN=1 gdn2=$F,TIERLM_Q4X_GDN=2 group=$F,TIERLM_Q4X_GROUP=1;;
  one)    ab one 2 900 python,human,essay 0 0 off=$F gdn=$F,$G plan=$F,$P async=$F,$A taps=$F,$T beside=$F,$B; seen one;;
  odd)    ab odd 2 900 python,human,essay 0 0 off=$F attn=$F,TIERLM_Q4X_ATTN_ONE=1 half=$F,TIERLM_Q4X_EX_HALF=1; seen odd;;
  narrow) rm -f $OUT/w-*.txt; SPEC='{"speculative":true,"draft_max":4,"draft_p_min":0.5}' ab narrow ${TURNS:-2} ${N:-900} python,human,essay 0 0 off=$F,TIERLM_SPEC_TRACE=$OUT/w-off.txt five=$F,$FIVE,TIERLM_SPEC_TRACE=$OUT/w-five.txt attn4=$F,TIERLM_Q4X_ATTN_ONE=4,TIERLM_SPEC_TRACE=$OUT/w-attn4.txt; seen narrow
          echo '-- checks by guesses made (0 to 7):'; for w in $OUT/w-*.txt; do echo "$(basename $w) $(awk '{c[$2]++} END{for(i=0;i<=15;i++) if(c[i]) printf "%d:%d ",i,c[i]}' $w)"; done;;
  five)   ab five 2 900 python,human,essay 0 0 off=$F five=$F,$FIVE; seen five;;
  talk)   python "$R/rebuild/results/5080-2026-12-29-replies-engine/talk.py" talk 3 2 3 3000 $G $P $A $T $B 2>&1 | tee $OUT/talk.txt;;
  code)   ab code 6 2500 python,human 1 6 off five=$FIVE;;
  prompt) for s in off on; do x=(); [ $s = on ] && x=(${FIVE//,/ }); env -u MODEL MODELS="$MODELS" python "$R/rebuild/referee/small-card.py" $OUT/prompt-$s "$EXE" prompts "${MODEL#$MODELS/}" ctx=$CTX hot_experts=true "${x[@]}" 2>&1 | tee $OUT/prompt-$s.txt; done;;
  *) echo "no such step: $step"; exit 1;; esac; done
echo "=== done $(date +%H:%M:%S)"
