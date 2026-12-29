# q1.sh: the first queue: accuracy off, on, the build before, I8, I8+BF16; then speed off, on, on, off.
D=$(dirname "$0"); L="bash $D/lock.sh bash"
$L $D/acc.sh off
$L $D/acc.sh on TIERLM_Q4X_PREFILL_BF16=1
BIN=bin0 $L $D/acc.sh old
$L $D/acc.sh i8 TIERLM_Q4X_PREFILL_I8=1
$L $D/acc.sh i8bf TIERLM_Q4X_PREFILL_I8=1 TIERLM_Q4X_PREFILL_BF16=1
$L $D/base.sh off1
$L $D/base.sh on1 TIERLM_Q4X_PREFILL_BF16=1
$L $D/base.sh on2 TIERLM_Q4X_PREFILL_BF16=1
$L $D/base.sh off2
echo Q1 DONE
