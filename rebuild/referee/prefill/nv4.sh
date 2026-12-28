#!/bin/bash
# nv4.sh OUTDIR IDS SET[=ENV,ENV...] ...: prompts of many lengths (LENS, default 80 from 60 to 5,985) read with each set of switches, against word by
# word ("step", made first if it isn't there; its text's own next words give the perplexity). Then their times (REPS reads of TIMES tokens).
# LG: the tierlm-logits.exe; M: the model. Uses the graphics card.
D="$(cd "$(dirname "$0")" && pwd -W)"; mkdir -p "$1"; cd "$1" || exit 1; IDS=$2; shift 2
LG=${LG:-C:/dev/tierlm-rebuild/build-release/tierlm-logits.exe}; M=${M:-C:/tierlm/models/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf}
export TIERLM_CTX=${CTX:-8192} TIERLM_ENGINE=2 TIERLM_MTP=0 TIERLM_DFLASH=0 TIERLM_STEP_TOP=100 TIERLM_BF16_Q8=1
tr -s ' ,\r\n' '\n' < "$IDS" | grep -E '^[0-9]+$' | head -${N:-6000} > ids.all; tr '\n' ' ' < ids.all > ids.txt
[ -s step.txt ] || { $LG "$M" --step $(cat ids.txt) > step.txt 2> step.err; echo "word by word: $(wc -l < step.txt) lines"; }
for x in "$@"; do n=${x%%=*}; e=${x#"$n"}; e=${e#=}
 env ${e//,/ } TIERLM_PROMPT_LENS=${LENS:-$(seq -s, 60 75 5985)} $LG "$M" @ids.txt > l-$n.txt 2> l-$n.err; echo "$n rc $?"; grep -E "native 4-bit|isn't read|error|RAM pool" l-$n.err | head -4 | cut -c1-200
 env ${e//,/ } TIERLM_PROMPT_LENS=${TIMES:-512,1024,2048,4096} TIERLM_PROMPT_REPEAT=${REPS:-5} $LG "$M" @ids.txt 2>&1 >/dev/null | grep "^time: again" | awk '{a[$3]=a[$3]" "$7} END{for(k in a) print "   "k" tokens:"a[k]" tok/s"}' | sort -n -k1
done
python "$D/nv4.py" ids.all step.txt $(for x in "$@"; do echo l-${x%%=*}.txt; done)
