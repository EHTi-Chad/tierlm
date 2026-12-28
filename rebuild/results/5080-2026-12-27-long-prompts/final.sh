# final.sh: the last build: Qwen4 NVFP4 with a RAM pool (complete replies through MSVC, long prompts between), then other models: a code word in a 4,900-token text and a short code reply
cd /c/dev/referee/qsa; X=C:/dev/tierlm-rebuild/build-dev/ts-9.exe; W=C:/dev/tierlm-rebuild/web; rm -f srv/server.log
python srv.py start $X $W TIERLM_TEST_PC_RAM_MB=31700,10000 TIERLM_RAM_POOL_MB=17600; python srv.py load ctx=262144 draft_max=3 speculative=true lookup=-1 live_experts=true | cut -c1-40
python srv.py chat long2.txt 80 0 f-a; python srv.py chat human.txt 9000 1 f-c1; python srv.py chat longq.txt 80 0 f-b; python srv.py chat human.txt 9000 1 f-c2; python srv.py chat human.txt 9000 1 f-c3; python srv.py stop
python cc.py txt-f-c?.txt 2>/dev/null; grep -E "tokens at once|no place|error|RAM pool: .* of the" srv/server.log | cut -c1-170
one(){ export MDIR=$1 MODEL=$2; n=$3; python srv.py start $X $W >/dev/null; python srv.py load lookup=-1 live_experts=true | cut -c1-150; python srv.py chat longq.txt 60 0 f-$n-l; python srv.py chat human.txt 200 0 f-$n-h; python srv.py stop >/dev/null; echo "$n: $(head -c 90 txt-f-$n-l.txt | tr '\n' ' ') // $(sed -n 6,9p txt-f-$n-h.txt | tr '\n' ' ' | cut -c1-120)"; sleep 2; }
one C:/tierlm/models empero-ai/Qwen3.8-9B-Distill-GGUF/Qwen3.8-9B-Q8_0.gguf q38
one C:/dev/models Llama-3.2-3B-Instruct-Q8_0.gguf llama
one C:/dev/models gemma-3-4b-it-Q8_0.gguf gemma
one C:/dev/models GLM-4.7-Flash-Q4_K_M.gguf glm
one C:/tierlm/models lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf q36
one C:/tierlm/models unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf q4km
one C:/dev/models Qwen4-IQ3/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf iq3
