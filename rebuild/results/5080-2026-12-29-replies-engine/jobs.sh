# jobs.sh FOLDER JOB...: this test's jobs, each its own turn on the card, from the program copied to C:/dev/referee/replies-eng/FOLDER
R=/c/dev/referee/replies-eng; D=/c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-29-replies-engine; V=$1; shift; export EXE=C:/dev/referee/replies-eng/$V/tierlm-server.exe
A=TIERLM_Q4X_COMMIT_ASYNC=1 B=TIERLM_Q4X_TAPS_ONE=1 C=TIERLM_Q4X_DFL_BESIDE=1 O=TIERLM_Q4X_ATTN_ONE=1 H=TIERLM_Q4X_EX_HALF=1 F=TIERLM_Q4X_GDN_ONE=1 P=TIERLM_Q4X_PLAN_FAST=1
cd $R
for j in "$@"; do unset KV WHOLE
  case $j in
    bs)   c="bash $D/sw.sh $V-bs 1 python,human,essay 500 off beside=$C both=$B,$C beside2=$C" ;;                     # greedy: the guess behind the check
    at)   c="bash $D/sw.sh $V-at 1 python,human,essay 500 off attn=$O half=$H all=$A,$B,$C,$O,$H,$F,$P" ;;                   # greedy: attention, experts, all of them
    whole) export KV="hot_experts=false live_experts=false"; c="bash $D/sw.sh $V-whole 1 python,essay 400 off off2 half=$H plan=$P all=$A,$B,$C,$O,$H,$F,$P" ;;      # whole layers' experts in VRAM, where the pipelined kernels run
    at4)  c="bash $D/sw.sh $V-at4 1 python,human,essay 500 off attn4=TIERLM_Q4X_ATTN_ONE=4 beside=$C bc=$B,$C" ;;
    fg)   c="bash $D/sw.sh $V-fg 1 python,human,essay 500 off gdn1=$F gdn1a=$F,$A" ;;                                  # greedy: DeltaNet's middle, and with the async commit
    sF)   c="python $D/talk.py $V-sF 1 2 2 700 $F $A" ;;
    sG)   export WHOLE=1; c="python $D/talk.py $V-sG 1 2 2 700 $P $H" ;;
    all)  c="bash $D/sw.sh $V-all 1 python,human,essay,sum,long 900 off all=$A,$B,$C,$O,$H,$F,$P" ;;                          # greedy, longer
    A2)   c="python $D/talk.py $V-A2 2 2 2 900 $A" ;;                                                                  # sampled: the async commit
    A3)   c="python $D/talk.py $V-A3 1 2 3 900 $A TIERLM_Q4X_GDN_MID=1" ;;                                             # ... with the old crash's other half
    A4)   c="python $D/talk.py $V-A4 1 1 3 3000 $A" ;;                                                                 # ... long replies
    sB)   c="python $D/talk.py $V-sB 1 2 2 700 $B" ;;
    sC)   c="python $D/talk.py $V-sC 1 2 3 900 $C" ;;
    sD)   c="python $D/talk.py $V-sD 1 2 2 700 $O" ;;
    sE)   export WHOLE=1; c="python $D/talk.py $V-sE 1 2 2 700 $H" ;;
    sall) c="python $D/talk.py $V-sall 2 2 2 900 $A $B $C $O $H $F $P" ;;
  esac
  bash lock.sh "eng-$j" $c > $V-$j.txt 2>&1
  echo "$j done $(date +%H:%M:%S)" >> $V.log
done
