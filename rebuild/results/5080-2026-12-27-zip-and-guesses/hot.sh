# hot.sh ROUND NAMES...: no guesses / guesses as before / guesses from the VRAM experts only
cd /c/dev/referee; X=C:/dev/tierlm-rebuild/build-release/tierlm-server.exe; R=$1; shift
r(){ n=$1; export MODELS=$2; f=$3; u=$4; shift 4; rm -rf ncab/$n; mkdir -p ncab/$n; cp -r z13/$u/tierlm-usage ncab/$n/; python ncab/sc2.py C:/dev/referee/ncab/$n $X prompts $f "$@" > ncab/$n.out 2>&1
 echo "$n: $(grep -m1 '^{' ncab/$n.out | sed 's/"left_mb".*//' | cut -c1-260)"; grep -hE "tokens at" ncab/$n/log.txt | tail -3 | grep -oE "[0-9.]+ tokens per check.*guessing [0-9.]+ ms, checking [0-9.]+ ms"; }
for k in "$@"; do case $k in
 q36) A="C:/tierlm/models lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf qwen36";;
 glm) A="C:/dev/models GLM-4.7-Flash-Q4_K_M.gguf glm";;
 cn) A="C:/dev/models Qwen3-Coder-Next-Q4_K_M.gguf coder";;
 ink) A="C:/dev/models Inkling-2-Mini-UD-Q8_K_XL.gguf ink";; esac
 r $k-new$R $A; r $k-none$R $A speculative=false; r $k-old$R $A TIERLM_Q4X_HOT_GUESS=0; for v in none old; do cmp ncab/$k-new$R/greedy.txt ncab/$k-$v$R/greedy.txt && echo "greedy text same as $v"; done; done
