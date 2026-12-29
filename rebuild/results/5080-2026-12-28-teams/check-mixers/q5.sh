# q5.sh: the fifth queue: two connections in the real server, two hidden-code chats sent at the same moment, 4 rounds; switch on, then off.
D=$(dirname "$0"); L="bash $D/lock2.sh"; S=C:/dev/referee/checker/bin/tierlm-server.exe; W=C:/dev/referee/checker
PARTS=M CONN=2 $L python $D/chat.py $W/conn-on $S TIERLM_Q4X_PREFILL_BF16=1 > $W/conn-on.txt 2>&1
PARTS=M CONN=2 $L python $D/chat.py $W/conn-off $S > $W/conn-off.txt 2>&1
echo Q5 DONE
