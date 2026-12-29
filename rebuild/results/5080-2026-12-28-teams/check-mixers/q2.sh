# q2.sh: the second queue: the real server (continued chats, reply speed, a long prompt), order off, on, on, off;
# then long prompts in tierlm-logits (speed at 40,960 and 65,536 tokens; the next word after 40,960, 65,536 and 81,951).
D=$(dirname "$0"); L="bash $D/lock.sh"; B=BF16; S=C:/dev/referee/checker/bin/tierlm-server.exe; W=C:/dev/referee/checker
$L python $D/chat.py $W/chat-off1 $S > $W/chat-off1.txt 2>&1
$L python $D/chat.py $W/chat-on1 $S TIERLM_Q4X_PREFILL_BF16=1 > $W/chat-on1.txt 2>&1
$L python $D/chat.py $W/chat-on2 $S TIERLM_Q4X_PREFILL_BF16=1 > $W/chat-on2.txt 2>&1
$L python $D/chat.py $W/chat-off2 $S > $W/chat-off2.txt 2>&1
export IDS=C:/dev/referee/checker/ids-long.txt
LENS=40960,65536 REPS=2 $L bash $D/run.sh long-off1
LENS=40960,65536 REPS=2 $L bash $D/run.sh long-on1 TIERLM_Q4X_PREFILL_BF16=1
LENS=40960,65536 REPS=2 $L bash $D/run.sh long-on2 TIERLM_Q4X_PREFILL_BF16=1
LENS=40960,65536 REPS=2 $L bash $D/run.sh long-off2
LENS=20000,40960,65536,81951 $L bash $D/run.sh long-off
LENS=20000,40960,65536,81951 $L bash $D/run.sh long-on TIERLM_Q4X_PREFILL_BF16=1
echo Q2 DONE
