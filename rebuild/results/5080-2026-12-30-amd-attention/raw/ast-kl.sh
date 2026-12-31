# ast-kl.sh: the next word's probabilities after 60 prompt lengths (40 to 6,000 tokens): plain attention against the new one, and NVIDIA's plain against its own
cd /c/dev/referee/ast-kl; L=C:/dev/tierlm-rebuild/build-amdtest/tierlm-logits.exe; M=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
TIERLM_TEXT=C:/dev/referee/ast-kl/text.txt TIERLM_IDS_ONLY=1 $L $M 0 2> ids.err | tr -d '\r' > ids; wc -w ids; tail -1 ids.err | cut -c1-100
n=$(wc -w < ids); [ "$n" -gt 6000 ] || { echo "too few ids"; exit 1; }
export TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_PROMPT_LENS=$(python -c "print(','.join(str(int(40*(150)**(i/59)))for i in range(60)))") TIERLM_KV_LAYERS_RAM=0 TIERLM_VRAM_MB=13000
A="TIERLM_Q4X_TEST_AMD=1 TIERLM_Q4X_NORM_WIDE=0 TIERLM_Q4X_LATE_PLE=0 TIERLM_Q4X_ROUTER2=0 TIERLM_Q4X_PREFILL_TC=1 TIERLM_Q4X_PREFILL_STREAM=1"
run() { o=$1; shift; env "$@" timeout 280 $L $M @ids > $o 2> $o.err; echo "$o exit $? lines $(wc -l < $o)"; }
run off $A; run on $A TIERLM_Q4X_PREFILL_ATT_ST=1; run off2 $A; run nv_attn0 TIERLM_Q4X_PREFILL_ATT=0 TIERLM_Q4X_PF_SPARSE=0; run nv A=1
grep -h "attention on the matrix" on.err; head -c 160 on; echo
python C:/dev/referee/ast-kl.py
