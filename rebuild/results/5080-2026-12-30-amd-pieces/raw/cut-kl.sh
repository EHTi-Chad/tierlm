cd /c/dev/referee/ast-kl; L=C:/dev/tierlm-rebuild/build-amdtest/tierlm-logits.exe; M=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
export TIERLM_CTX=8192 TIERLM_STEP_TOP=100 TIERLM_PROMPT_LENS=$(python -c "print(','.join(str(int(40*(150)**(i/59)))for i in range(60)))") TIERLM_KV_LAYERS_RAM=0 TIERLM_VRAM_MB=13000
A="TIERLM_Q4X_TEST_AMD=1 TIERLM_Q4X_NORM_WIDE=0 TIERLM_Q4X_LATE_PLE=0 TIERLM_Q4X_ROUTER2=0 TIERLM_Q4X_PREFILL_TC=1 TIERLM_Q4X_PREFILL_STREAM=1 TIERLM_Q4X_PREFILL_ATT_ST=1"
run() { o=$1; shift; env "$@" timeout 280 $L $M @ids > $o 2> $o.err; echo "$o exit $? lines $(wc -l < $o)"; }
run cbase $A; cmp cbase on && echo "without it: the same as before this change"; run ccut $A TIERLM_Q4X_PREFILL_STREAM_CUT=1; grep -h "in pieces" ccut.err
python - <<'P'
import re
s=open('C:/dev/referee/ast-kl.py').read()
s=re.sub(r"for n in\([^)]*\)\)?\}?","for n in('cbase','ccut','nv')}",s,1); s=re.sub(r"for a,b,w in\(.*\):\n","for a,b,w in(('cbase','ccut','whole products -> in pieces'),('nv','cbase',\"NVIDIA's defaults to whole\"),('nv','ccut',\"NVIDIA's defaults to pieces\")):\n",s,1)
open('C:/dev/referee/cut-kl.py','w').write(s)
P
python C:/dev/referee/cut-kl.py
