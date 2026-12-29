# mkdocs.sh: the long real text's tokens (86,918), no model loaded: the repo's docs joined, then tierlm-logits as a tokenizer.
cd /c/dev/referee/checker
python - <<'PY'
R='C:/dev/tierlm-rebuild'
t=''.join(open(R+f,encoding='utf-8').read() for f in('/docs/ARCHITECTURE.md','/docs/GETTING_STARTED.md','/docs/FAQ.md','/docs/TOOLS.md','/docs/CONSOLE.md','/docs/API.md','/docs/BUILD.md'))
open('C:/dev/referee/checker/docs-text.txt','w',encoding='utf-8',newline='\n').write(t)
PY
TIERLM_TEXT=C:/dev/referee/checker/docs-text.txt TIERLM_IDS_ONLY=1 bin/tierlm-logits.exe C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf 0 > ids-docs-raw.txt
# ids-long.txt (q2): C:/dev/referee/qsa/ids.txt's 40,976 tokens, then the same again without the first one (81,951).
