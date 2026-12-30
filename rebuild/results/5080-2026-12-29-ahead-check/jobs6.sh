# jobs6.sh JOB: the held greedy texts at 8 and 12 GB again. There prompts are read 512 and 1,024 tokens at once, under the switch's 2,048, so f8-on1 and
# f12-on1 never ran the path; TIERLM_Q4X_PREFILL_AHEAD_MIN makes it run (a test setting, not what users get)
H=$(cd "$(dirname "$0")" && pwd); A=TIERLM_Q4X_PREFILL_AHEAD=1; S="bash $H/srv.sh"
case $1 in
fm) export PARTS=HT FIXED=1; VLIM=8000 $S f8-onm $A TIERLM_Q4X_PREFILL_AHEAD_MIN=256; VLIM=12000 $S f12-onm $A TIERLM_Q4X_PREFILL_AHEAD_MIN=512;;
*) echo "no job $1"; exit 2;;
esac
