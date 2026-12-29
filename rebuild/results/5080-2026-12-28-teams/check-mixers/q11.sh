# q11.sh: two connections again with short texts (about 1,100 tokens each), so that both prompts fit one piece and the engine reads them
# in one pass ("several conversations' prompts are read in one pass" in the log): the first test's texts were too long for that.
D=$(dirname "$0"); L="bash $D/lock2.sh"; S=C:/dev/referee/checker/bin/tierlm-server.exe; W=C:/dev/referee/checker; export PARTS=M CONN=2 MCHARS=3500
$L python $D/chat.py $W/conn2-on $S TIERLM_Q4X_PREFILL_BF16=1 > $W/conn2-on.txt 2>&1
$L python $D/chat.py $W/conn2-off $S > $W/conn2-off.txt 2>&1
echo Q11 DONE
