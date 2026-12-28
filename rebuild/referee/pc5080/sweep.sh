# sweep.sh FILE NAME [ENV...]: release build (RTX 50 code) against RTX 20 and 30 code, word by word and whole prompts
M=$1 N=$2; shift 2; cd /c/dev/referee/ds4; mkdir -p sw; export TIERLM_CTX=4096 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/ds4/sw/$N.note TIERLM_PROMPT_LENS=17,64,129,240,300
for b in "release 12" "sm75-test 7" "sm86-test 8"; do set -- $b "${@:3}"; L=../../tierlm-rebuild/build-$1/tierlm-logits.exe; [ $1 = release ] && cc= || cc=TIERLM_Q4X_TEST_CC=$2
 env $cc $X timeout ${T:-120} $L $M --step @i$W > sw/$N.$1.step 2> sw/$N.$1.err; a=$?
 env $cc $X timeout ${T:-120} $L $M @i$W > sw/$N.$1.lens 2> sw/$N.$1.lerr; echo "$N $1 exits $a $? lines $(cat sw/$N.$1.step | wc -l) $(cat sw/$N.$1.lens | wc -l) $(grep -hiE '^error|refus' sw/$N.$1.err sw/$N.$1.lerr | head -2 | cut -c1-150)"; done
python kl.py sw/$N.release.step sw/$N.sm75-test.step sw/$N.sm86-test.step; python kl.py sw/$N.release.lens sw/$N.sm75-test.lens sw/$N.sm86-test.lens
