cd /c/dev/tierlm-rebuild; O=C:/dev/referee/iq3/hard; X=C:/dev/tierlm-rebuild/build-release/tierlm-server.exe; OLD=C:/dev/tierlm-rebuild/build-sm86-test/tierlm-server.exe
F=Qwen4-IQ3/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf; T="python rebuild/referee/small-card.py"; R=TIERLM_TEST_PC_RAM_MB=32140,25080; export MODELS=C:/dev/models
r(){ n=$1; shift; "$@" > $O/$n.out 2>&1; echo "$n: $(head -c 420 $O/$n.out | head -1)"; grep -E "at once|16 tokens" $O/$n.out | head -2 | cut -c1-170; }
r held-f16 $T $O/held-f16 $X prompts $F vram_limit_mb=7150 $R 'kv_type="f16"' live_experts=false
r held-q4 $T $O/held-q4 $X prompts $F vram_limit_mb=7150 $R 'kv_type="q4_0"' live_experts=false
r rtx30-f16 $T $O/rtx30-f16 $OLD prompts $F vram_limit_mb=7150 $R 'kv_type="f16"' TIERLM_Q4X_TEST_CC=8
r glm-lent $T $O/glm-lent $X prompts GLM-4.7-Flash-Q4_K_M.gguf vram_limit_mb=12000 'kv_type="q8_0"'
r glm-kept $T $O/glm-kept $X prompts GLM-4.7-Flash-Q4_K_M.gguf vram_limit_mb=12000 'kv_type="q8_0"' TIERLM_PROMPT_LEND=0
