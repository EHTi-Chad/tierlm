# run.sh EXENAME "NVCC FLAGS" [POS0 ...]   (env RHO, REPS): builds attn2_gpu.cu without the card, then takes the card's lock for the run only
E=$1; F=$2; shift 2; O=C:/dev/referee/attn2
NORUN=1 cmd //c "C:\\dev\\tierlm-rebuild\\engine\\kernels\\tests\\attn2_gpu.bat" "$O" "$E" "$F" > $O/$E.build.log 2>&1 || { echo BUILD FAILED; grep -E "error|Error" $O/$E.build.log | head -30; exit 1; }
for i in $(seq 1 60); do mkdir C:/dev/referee/card.lock 2>/dev/null && break; echo "card busy ($(cat C:/dev/referee/card.lock/owner.txt 2>/dev/null)), waiting"; sleep 45; done
[ -d C:/dev/referee/card.lock ] && [ ! -f C:/dev/referee/card.lock/owner.txt ] || { echo "no lock"; exit 1; }
echo "attention builder (attn2_gpu $E)" > C:/dev/referee/card.lock/owner.txt
trap 'rm -rf C:/dev/referee/card.lock' EXIT
nvidia-smi --query-compute-apps=name --format=csv,noheader | grep -i tierlm && { echo "a tierlm program is on the card: not running"; exit 1; }
cd $O && ./$E.exe "$@" 2>&1 | tee -a $O/$E.out
