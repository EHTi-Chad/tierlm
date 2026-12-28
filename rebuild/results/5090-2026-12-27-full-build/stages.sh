# stages.sh: where a long prompt's time goes, all experts in VRAM, 256K, f16, no drafter; then the plain times
W=/c/dev/referee/n1227; mkdir -p $W/st; cd $W/st; LG=C:/dev/tierlm-rebuild/build-release/tierlm-logits.exe; M=G:/Models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf
[ -s ids ] || { cat $W/src-0914/docs/ARCHITECTURE.md $W/src-0914/docs/GETTING_STARTED.md > t.txt; TIERLM_TEXT=C:/dev/referee/n1227/st/t.txt TIERLM_IDS_ONLY=1 $LG $M --step 1 2>/dev/null | tr -s ' \n' ' ' | sed 's/^ //;s/ $//' | cut -d' ' -f1-16384 > ids; }; wc -w ids
export TIERLM_CTX=262144 TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_PROMPT_REPEAT=4
r(){ n=$1; shift; env TIERLM_VRAM_NOTE=C:/dev/referee/n1227/st/note-$n.txt TIERLM_PROMPT_LENS=4096,8192,16384 "$@" $LG $M @ids > /dev/null 2> $n.err; echo "== $n rc $?"; grep -E "^time:|error|no room|refus" $n.err | cut -c1-200; }
r plain; r fuse TIERLM_Q4X_PREFILL_FUSE=1; r bn64 TIERLM_Q4X_PREFILL_BN=64; r p8192 TIERLM_Q4X_PREFILL_PIECE=8192; r plain2; r fuse2 TIERLM_Q4X_PREFILL_FUSE=1
r prof TIERLM_Q4X_PREFILL_PROF=2 TIERLM_PROMPT_REPEAT=2
