# q4.sh: the fourth queue: the server test again with the switch off (the first stopped at a printing fault of the script, see README);
# the build before the change with the whole-number kernel switched off (it has it on by default); memory given back at unload, on and off;
# the switch with the up+gate kernel off (does it say that it isn't used?).
D=$(dirname "$0"); L="bash $D/lock2.sh"; S=C:/dev/referee/checker/bin/tierlm-server.exe; W=C:/dev/referee/checker
PARTS=EC $L python $D/chat.py $W/chat-off3 $S > $W/chat-off3.txt 2>&1
BIN=bin0 $L bash $D/acc.sh old-i8off TIERLM_Q4X_PREFILL_I8=0
N=3 $L python $D/leak.py $W/leak-on $S TIERLM_Q4X_PREFILL_BF16=1 > $W/leak-on.txt 2>&1
N=3 $L python $D/leak.py $W/leak-off $S > $W/leak-off.txt 2>&1
LENS=4096 REPS=1 $L bash $D/run.sh noupgate TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_HC_UPGATE=0
echo Q4 DONE
