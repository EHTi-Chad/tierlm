# rel-test.sh: waits for the release zip, then its own program with this PC's models, one at a time
R=C:/dev/tierlm-rebuild; O=C:/dev/referee/rel0913; Z=$R/dist/tierlm-0.9.13-windows.zip; T=C:/tierlm/models
rm -rf "$O"; mkdir -p "$O"; sha256sum $Z; stat -c '%s bytes' $Z
sh $R/rebuild/referee/pc5080/zip-try.sh $Z $O llama3b gemma4b qwen25 qwen3 olmoe q38-9b glm gemma27 ink qwen36 nvfp4 coder picture
X=$O/zip/tierlm-server.exe; export MODELS=$T; ls $O/zip $O/zip/licenses
python $R/rebuild/referee/small-card.py $O/tester $X prompts unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf 'kv_type="q4_0"' draft_max=4 lookup=4 vram_limit_mb=7600 hot_experts=true | grep '^{' | cut -c1-400
python $R/rebuild/referee/small-card.py $O/q4km $X prompts unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf draft_max=4 hot_experts=true | grep '^{' | cut -c1-400
timeout 900 python $R/rebuild/referee/small-card.py $O/nemo $X use unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf | grep '^{' | cut -c1-400
