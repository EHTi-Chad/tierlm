# q4.sh: the first queue of the build with the scales fixed (b2): the same reading off and on at 40 lengths in each card layout, and which version is the faster
H=$(cd "$(dirname "$0")" && pwd)
A=TIERLM_Q4X_PREFILL_AHEAD=1; AP="$A TIERLM_Q4X_PREFILL_AHEAD_POISON=1"
L12="TIERLM_VRAM_MB=12000 TIERLM_HOT=live"; L8="TIERLM_VRAM_MB=8000 TIERLM_HOT=live TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=4"
P="TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=12500"; WL="TIERLM_HOT=live"
T="LENS=4096,16384 REPS=3 base"
bash $H/q.sh 4 \
 "acc w-off + acc w-on $A + acc w-onp $AP + ALL=0 acc w0-off + ALL=0 acc w0-on $A" \
 "$T d-off1 + $T d-ring1 $A + $T d-plain1 $A TIERLM_Q4X_PREFILL_AHEAD_PLAIN=1 + $T d-guess1 $A TIERLM_Q4X_PREFILL_AHEAD_GUESS=1 + $T d-mb12 $A TIERLM_Q4X_PREFILL_AHEAD_MB=12 + $T d-mb144 $A TIERLM_Q4X_PREFILL_AHEAD_MB=144 + $T d-plain2 $A TIERLM_Q4X_PREFILL_AHEAD_PLAIN=1 + $T d-ring2 $A + $T d-guess2 $A TIERLM_Q4X_PREFILL_AHEAD_GUESS=1 + $T d-off2" \
 "acc l12-off $L12 + acc l12-on $L12 $A + acc l12-onp $L12 $AP + acc wl-off $WL + acc wl-on $WL $A + acc wl-onp $WL $AP" \
 "acc l8-off $L8 + acc l8-on $L8 $A + acc l8-onp $L8 $AP + acc p-off $P + acc p-on $P $A" \
 "$T e-l12-off1 $L12 + $T e-l12-ring1 $L12 $A + $T e-l12-plain1 $L12 $A TIERLM_Q4X_PREFILL_AHEAD_PLAIN=1 + $T e-l12-guess1 $L12 $A TIERLM_Q4X_PREFILL_AHEAD_GUESS=1 + $T e-l12-guess2 $L12 $A TIERLM_Q4X_PREFILL_AHEAD_GUESS=1 + $T e-l12-plain2 $L12 $A TIERLM_Q4X_PREFILL_AHEAD_PLAIN=1 + $T e-l12-ring2 $L12 $A + $T e-l12-off2 $L12"
