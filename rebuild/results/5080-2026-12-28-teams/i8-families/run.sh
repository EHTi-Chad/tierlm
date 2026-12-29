# run.sh NAME MODEL CTX WHAT...   (part 5: gemm_i8 with other families; one model's run under the card lock)
# WHAT: acc (off and on at many lengths, STEP_TOP=100), prof (stage times), speed (whole prompts, off on off on), reply (800 greedy tokens after a long prompt, off on off on)
# Settings from the environment: LENS (acc), SLENS (speed lengths), RLEN (reply's prompt length), X="ENV=V ..." for both sides
N=$1; M=$2; C=$3; shift 3
W=/c/dev/referee/i8-families/w; B=/c/dev/referee/i8-families/bin/tierlm-logits.exe; cd $W
: ${LENS:=$(seq -s, 197 61 3064)} ${SLENS:=2048,8192,16384} ${RLEN:=16384}
lock() { until mkdir /c/dev/referee/card.lock 2>/dev/null; do sleep 0.1; done; echo "i8-families tester (part 5), $N, $(date +%H:%M)" > /c/dev/referee/card.lock/owner.txt; HELD=1; }
unlock() { [ "$HELD" = 1 ] && rm -rf /c/dev/referee/card.lock; HELD=0; }
trap unlock EXIT
# the lock first; then, if a tierlm program still runs that isn't an agent's (Chad's own), give the lock back and wait for it
while :; do lock; tasklist | grep -qi "tierlm-" || break; unlock; echo "a tierlm program runs without the lock: waiting"; sleep 60; done
base="TIERLM_CTX=$C TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_SPEC_OFF=1 TIERLM_TIMING=1 $X"
note() { [ -f note-$N.base$s ] && cp note-$N.base$s note-$N.$1; echo TIERLM_VRAM_NOTE=C:/dev/referee/i8-families/w/note-$N.$1; }
for what in "$@"; do case $what in
base) for s in 0 1; do env $base TIERLM_Q4X_PREFILL_I8=$s TIERLM_VRAM_NOTE=C:/dev/referee/i8-families/w/note-$N.base$s TIERLM_PROMPT_LENS=300 $B "$M" @ids-$N.txt > /dev/null 2> $N.base$s.err; echo "$N base I8=$s rc $?: $(cat note-$N.base$s 2>/dev/null | tr '\n' ' ')"; grep -E "VRAM|RAM|experts|SSD|refus|error|whole numbers" $N.base$s.err | cut -c1-220 | head -30; done ;;
exact) cmd //c "C:\\dev\\referee\\i8-families\\w\\exact.bat $N $(cygpath -w "$M")"; cat exact-$N.log ;;
acc) for s in 0 1; do env $base $(note ${AT:-acc}$s) TIERLM_Q4X_PREFILL_I8=$s TIERLM_STEP_TOP=100 TIERLM_PROMPT_LENS=$LENS $B "$M" @ids-$N.txt > $N.${AT:-acc}$s.txt 2> $N.${AT:-acc}$s.err; echo "$N acc I8=$s rc $? lines $(wc -l < $N.${AT:-acc}$s.txt)"; done ;;
prof) for s in 0 1; do env $base $(note prof$s) TIERLM_Q4X_PREFILL_I8=$s TIERLM_Q4X_PREFILL_PROF=2 TIERLM_PROMPT_LENS=${PLEN:-2048},${PLEN:-2048} $B "$M" @ids-$N.txt > /dev/null 2> $N.prof$s.err; echo "$N prof I8=$s rc $?"; grep -E "\[prefill\] [0-9]+ tokens" $N.prof$s.err | tail -1 | cut -c1-900; done ;;
speed) for r in 1 2; do for s in 0 1; do env $base $(note sp$s$r) TIERLM_Q4X_PREFILL_I8=$s TIERLM_PROMPT_LENS=$SLENS TIERLM_PROMPT_REPEAT=${REPS:-3} $B "$M" @ids-$N.txt > /dev/null 2> $N.sp$s.$r.err; echo "$N speed I8=$s start $r rc $?"; grep -E "^time:" $N.sp$s.$r.err | grep -v load | cut -c1-200; done; done ;;
reply) python -c "open('r-$N.txt','w').write(' '.join(open('ids-$N.txt').read().split()[:$RLEN]))"
  for r in 1 2; do for s in 0 1; do env $base $(note rp$s$r) TIERLM_Q4X_PREFILL_I8=$s $B "$M" --gen 800 @r-$N.txt > $N.rp$s.$r.txt 2> $N.rp$s.$r.err; echo "$N reply I8=$s start $r rc $?"; grep -E "^time:" $N.rp$s.$r.err | grep -v load | cut -c1-200; done; done ;;
esac; done
grep -hiE "error|refus|isn't read|whole numbers|no room|RAM pool|long prompts|loaded|engine: replies" $N.*.err | sort | uniq -c | cut -c1-230
