# q6.sh: the real server: replies after prompts off and on (whole card and held to 12 GB; card memory), and continued chats with everything on
H=$(cd "$(dirname "$0")" && pwd)
A=TIERLM_Q4X_PREFILL_AHEAD=1
ALLON="TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_PREFILL_ATTN2=2 TIERLM_Q4X_PREFILL_GDN2=1 TIERLM_Q4X_PREFILL_I8=2"
bash $H/q.sh 6 \
 "reply r-w-off1 0 + reply r-w-on1 0 $A + reply r-w-on2 0 $A + reply r-w-off2 0" \
 "reply r-12-off1 12000 + reply r-12-on1 12000 $A + reply r-12-on2 12000 $A + reply r-12-off2 12000" \
 "PARTS=B srv c-on chat $ALLON $A + PARTS=B srv c-off chat $ALLON + PARTS=E WARM=1 ROUNDS=2 srv ce-on chat $ALLON $A + PARTS=E WARM=1 ROUNDS=2 srv ce-off chat $ALLON"
