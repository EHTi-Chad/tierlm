# q1.sh: the first round (see README.md). Stopped by hand at 03:35 after its first three loads (p-s8-off1, p-s8-on1, p-s8-on2): with one load a lock and two
# other queues on the card a load got a turn every six minutes. queue.sh took over with two loads a lock.
R=$(dirname "$0"); L="bash $R/lock.sh"
ON="TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=4"
s8="TIERLM_VRAM_MB=8000 TIERLM_HOT=live"
for v in off1 on1 on2; do
  case $v in on*) x=$ON;; *) x=;; esac
  $L bash $R/run.sh p-s8-$v $s8 TIERLM_Q4X_PREFILL_PROF=2 $x
done
