# t.sh NAME MODEL IDS EXACT TAG [ENV=V ...]: word by word and whole prompts against the exact answer (ONLY=step|lens: one of them)
: ${LG:=/c/dev/tierlm-rebuild/build-dev/tierlm-logits.exe}; N=$1 M=$2 I=$3 X=$4 O=$1.$5; shift 5; export TIERLM_CTX=${CTX:-4096} TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/ds4/$O.note
F=""; [ "$ONLY" = lens ] || { env "$@" timeout ${T:-280} $LG $M --step @$I > $O.step 2> $O.err; echo "$O step exit $? lines $(wc -l < $O.step)"; F="$O.step"; }
[ "$ONLY" = step ] || { env "$@" TIERLM_PROMPT_LENS=${LENS:-17,25,33,48,64,65,100,128,129,170,200,240,256,280,300} timeout ${T:-280} $LG $M @$I > $O.lens 2> $O.lerr; echo "$O lens exit $? lines $(wc -l < $O.lens)"; F="$F $O.lens"; }
grep -hiE "error|refus|RAM pool|pinned|SSD|at once|can't" $O.err $O.lerr 2>/dev/null | sort -u | cut -c1-200 | head -12
EXACT=$X ./plain_ref.exe $M $I $F | tail -n +2
