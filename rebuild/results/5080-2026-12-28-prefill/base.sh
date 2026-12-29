# base.sh TAG EXE MODEL [ENV=V ...]: prompt times at LENS (3 reads each) in one load, then stage times
T=$1; LG=$2; M=$3; shift 3; cd /c/dev/referee/qsa
export TIERLM_CTX=${CTX:-131072} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_VRAM_NOTE=C:/dev/referee/qsa/note-$T.txt "$@"
TIERLM_PROMPT_LENS=${LENS:-1024,2048,4096,8192,16384} TIERLM_PROMPT_REPEAT=${REPS:-2} $LG "$M" @ids.txt > /dev/null 2> $T.err; echo "$T rc $?"
grep -E "^time:|loaded|error|isn't read|long prompts" $T.err | cut -c1-260
