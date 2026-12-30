# jobs3.sh JOB: turns added after reading the first results
H=$(cd "$(dirname "$0")" && pwd); A=TIERLM_Q4X_PREFILL_AHEAD=1; S="bash $H/srv.sh"; R="bash $H/run.sh"
case $1 in
# the edge lengths on the whole card with the experts held where they are (TIERLM_HOT=live gave other bytes from start to start, off too)
edgef) export LENS=2032,2040,2046,2047,2048,2049,2050,2064,2100,4080,4095,4096,4097,4100,4106,4112,4113,4200,6143,6144,6145,6160; $R ef-off; $R ef-on $A; $R ef-onp $A TIERLM_Q4X_PREFILL_AHEAD_POISON=1; $R ef-off2;;
# replies again, eight starts more on the whole card would be long: two pairs more, the other order
r16c) export PARTS=R; $S r16-on3 TIERLM_Q4X_MEM_LOG=1 $A; $S r16-off3 TIERLM_Q4X_MEM_LOG=1; $S r16-off4 TIERLM_Q4X_MEM_LOG=1; $S r16-on4 TIERLM_Q4X_MEM_LOG=1 $A;;
r8c) export PARTS=R VLIM=8000; $S r8-on3 TIERLM_Q4X_MEM_LOG=1 $A; $S r8-off3 TIERLM_Q4X_MEM_LOG=1; $S r8-off4 TIERLM_Q4X_MEM_LOG=1; $S r8-on4 TIERLM_Q4X_MEM_LOG=1 $A;;
*) echo "no job $1"; exit 2;;
esac
