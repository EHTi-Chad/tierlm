# terms.sh PART: the experts' step in 1 to 3 four-bit terms. speed: whole prompts of 4,096 and 16,384 (all experts in VRAM, 256K, f16, no drafter). acc: 48 prompt lengths against word by word
W=/c/dev/referee/n1227; LG=${LG:-C:/dev/tierlm-rebuild/build-dev/tierlm-logits.exe}; M=G:/Models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf
export TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0
s(){ n=$1; shift; cd $W/st; env TIERLM_CTX=262144 TIERLM_PROMPT_REPEAT=3 TIERLM_VRAM_NOTE=C:/dev/referee/n1227/st/note-t.txt TIERLM_PROMPT_LENS=${LENS:-1024,4096,16384} "$@" $LG $M @ids > /dev/null 2> t-$n.err; echo "$n: $(grep '^time: again' t-$n.err | awk '{a[$3]=a[$3]" "$7} END{for(k in a) printf "%s:%s | ",k,a[k]}') $(grep -E 'native 4-bit|error' t-$n.err | cut -c1-120)"; }
a(){ n=$1; shift; cd $W/acc-nvfp4; env TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_VRAM_NOTE=C:/dev/referee/n1227/st/note-a.txt TIERLM_PROMPT_LENS=$(seq -s, 100 100 4900) "$@" $LG $M @ids > t-$n.txt 2> t-$n.err; echo "$n rc $? $(wc -l < t-$n.txt) $(grep -E 'native 4-bit|error' t-$n.err | cut -c1-120)"; }
N="TIERLM_Q4X_PREFILL_NV4=1 TIERLM_Q4X_NV4_TRIES=1"
case $1 in speed) s now; for t in 1 2 3; do s t$t-32 $N TIERLM_Q4X_NV4_TERMS=$t; s t$t-64 $N TIERLM_Q4X_NV4_TERMS=$t TIERLM_Q4X_PREFILL_BN=64; done; s now2;;
 acc) a now; for t in 1 2 3; do a t$t $N TIERLM_Q4X_NV4_TERMS=$t; done; python C:/dev/referee/n1227/terms.py;; esac
