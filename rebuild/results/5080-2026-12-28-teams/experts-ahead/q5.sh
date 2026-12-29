# q5.sh: stage times and whole prompts, off and on, in each card layout (the four prompt switches on; once with them off)
H=$(cd "$(dirname "$0")" && pwd)
A=TIERLM_Q4X_PREFILL_AHEAD=1; PR=TIERLM_Q4X_PREFILL_PROF=2
L12="TIERLM_VRAM_MB=12000 TIERLM_HOT=live"; L8="TIERLM_VRAM_MB=8000 TIERLM_HOT=live TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=4"
P="TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=12500"; WL="TIERLM_HOT=live"
P2="TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=9000"   # (a pool too small: some experts come from the drive)
S="LENS=4096 REPS=2 base"; T="IDS=C:/dev/referee/integ2/ids80k.txt LENS=1024,4096,16384,65536 REPS=3 base"
four() { echo "$T $1-off1 $2 + $T $1-on1 $2 $A + $T $1-on2 $2 $A + $T $1-off2 $2"; }
bash $H/q.sh 5 \
 "$S pw-off $PR + $S pw-on $A $PR + $S pwl-off $WL $PR + $S pwl-on $WL $A $PR + $S pl12-off $L12 $PR + $S pl12-on $L12 $A $PR + $S pl8-off $L8 $PR + $S pl8-on $L8 $A $PR + $S pp-off $P $PR + $S pp-on $P $A $PR + ALL=0 $S pw0-off $PR + ALL=0 $S pw0-on $A $PR" \
 "$(four tw '')" "$(four twl "$WL")" "$(four tl12 "$L12")" "$(four tl8 "$L8")" \
 "$(ALL=0; echo "ALL=0 $T tw0-off1 + ALL=0 $T tw0-on1 $A + ALL=0 $T tw0-on2 $A + ALL=0 $T tw0-off2") + $T tp-off $P + $T tp-on $P $A + LENS=2060,4096,6500 acc p2-off $P2 + LENS=2060,4096,6500 acc p2-on $P2 $A"
