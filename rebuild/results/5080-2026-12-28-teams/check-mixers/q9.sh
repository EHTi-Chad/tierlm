# q9.sh: reply speed right after a prompt, more of it: one warm-up reply, then 12 code replies of 400 tokens (the six tasks twice, each after
# its own prompt of about 1,000 tokens, a new chat each), order off, on, on, off.
D=$(dirname "$0"); L="bash $D/lock2.sh"; S=C:/dev/referee/checker/bin/tierlm-server.exe; W=C:/dev/referee/checker; export PARTS=E WARM=1 ROUNDS=2
$L python $D/chat.py $W/e-off4 $S > $W/e-off4.txt 2>&1
$L python $D/chat.py $W/e-on3 $S TIERLM_Q4X_PREFILL_BF16=1 > $W/e-on3.txt 2>&1
$L python $D/chat.py $W/e-on4 $S TIERLM_Q4X_PREFILL_BF16=1 > $W/e-on4.txt 2>&1
$L python $D/chat.py $W/e-off5 $S > $W/e-off5.txt 2>&1
echo Q9 DONE
