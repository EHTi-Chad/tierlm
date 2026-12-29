# q4.sh: the timing queue as it ran (after q-3, the accuracy queue): stage times, whole prompts, the dense model, the server.
# Its jobs are about a quarter of an hour each, as the other agent's turns on the card are.
H=$(cd "$(dirname "$0")" && pwd); cd $H
while ps -ef | grep -v grep | grep -q "q.sh 3 "; do sleep 5; done   # (one queue at a time)
P="TIERLM_Q4X_PREFILL_PROF=2 TIERLM_Q4X_MEM_LOG=1"; G=TIERLM_Q4X_PREFILL_GDN2; I=TIERLM_Q4X_PREFILL_I8
ALL="TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_PREFILL_ATTN2=2 $G=1 $I=2"; L="IDS=C:/dev/referee/integ2/ids80k.txt LENS=4096,16384,65536"
S="PARTS=BE WARM=1 ROUNDS=2"
# every card's code first (all weight types, sm_75 to sm_120): a compile fault found after the timings would cost them
bash lock.sh "gdn2-i8o check-cards nvidia" bash cc.sh nvidia > /c/dev/referee/integ2/cc-nvidia.out 2>&1
grep -q "NVIDIA ok" /c/dev/referee/integ2/cc-nvidia.out || { echo "check-cards nvidia failed: the queue stops" >> /c/dev/referee/integ2/q-4.log; exit 1; }
bash q.sh 4 \
 "REPS=1 base prof-gdn2nb $P $G=2 + REPS=1 base prof-tc2 $P TIERLM_Q4X_GDN_TC=2 + REPS=1 base prof-all $P $ALL + REPS=1 base prof-i81 $P $I=1 + base b-off-1 + base b-gdn2-1 $G=1 + base b-gdn2-2 $G=1 + base b-off-2" \
 "base c-off-1 + base c-i8o-1 $I=2 + base c-i8o-2 $I=2 + base c-off-2 + $L base a-off-1 + $L base a-all-1 $ALL + $L base a-all-2 $ALL + $L base a-off-2" \
 "ident off $I=0 + ident i3 $I=3 + ident i2 $I=2 + ident i1 $I=1 + ident q0 TIERLM_Q4X_PREFILL_Q8=0 $I=0 + ident q0i2 TIERLM_Q4X_PREFILL_Q8=0 $I=2 + dense d-off-1 $I=0 + dense d-i1-1 $I=1 + dense d-i2-1 $I=2 + dense d-i2-2 $I=2 + dense d-i1-2 $I=1 + dense d-off-2 $I=0 + acc q0 TIERLM_Q4X_PREFILL_Q8=0 + acc q0i2 TIERLM_Q4X_PREFILL_Q8=0 $I=2" \
 "$S srv chat-off-1 chat + $S srv chat-all-1 chat $ALL + $S srv chat-all-2 chat $ALL + $S srv chat-off-2 chat" \
 "base b-tc2-1 TIERLM_Q4X_GDN_TC=2 + base b-gdn2nb-1 $G=2 + REPS=1 base prof-r64 $P $G=1 TIERLM_Q4X_GDN2_ROWS=64 + REPS=1 base prof-i8o3 $P $I=3 + CONN=2 PARTS=M MCHARS=3500 srv conn-all chat $ALL + N=3 srv leak-all leak $ALL"
