cd /c/dev/tierlm-rebuild; O=C:/dev/referee/iq3/hard; X=C:/dev/tierlm-rebuild/build-release/tierlm-server.exe; T="python rebuild/referee/small-card.py"
r(){ n=$1; shift; "$@" > $O/$n.out 2>&1; echo "$n: $(head -1 $O/$n.out | cut -c1-430)"; }
export MODELS=C:/dev/models; r glm-by16 $T $O/glm-by16 $X prompts GLM-4.7-Flash-Q4_K_M.gguf vram_limit_mb=12000 'kv_type="q8_0"' TIERLM_Q4X_PREFILL=0
export MODELS=C:/tierlm/models; Q=unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
r big-lent-1 $T $O/big-lent-1 $X prompts $Q; r big-kept-1 $T $O/big-kept-1 $X prompts $Q TIERLM_PROMPT_LEND=0
r big-kept-2 $T $O/big-kept-2 $X prompts $Q TIERLM_PROMPT_LEND=0; r big-lent-2 $T $O/big-lent-2 $X prompts $Q
