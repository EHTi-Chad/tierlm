#!/bin/bash
# run.sh BIN OUTDIR [six|all]   records every tierlm-logits call of the tiny tests
BIN=$1; OUT=$2; SET=${3:-all}
rm -rf "$OUT"; mkdir -p "$OUT/t" "$OUT/u"
for d in t u; do
cat > "$OUT/$d/tierlm-logits" <<W
#!/bin/bash
n=\$(ls "$OUT/$d"/calls 2>/dev/null | wc -l); n=\$(printf %05d \$n); mkdir -p "$OUT/$d/calls"
out=\$("$BIN" "\$@" 2>"$OUT/$d/calls/\$n.err"); rc=\$?
printf '%s' "\$out" > "$OUT/$d/calls/\$n.out"; echo \$rc > "$OUT/$d/calls/\$n.rc"
env | grep '^TIERLM' | sort > "$OUT/$d/calls/\$n.env"
printf '%s\n' "\$out"; cat "$OUT/$d/calls/\$n.err" >&2; exit \$rc
W
chmod +x "$OUT/$d/tierlm-logits"
done
cd /home/claude/src/w3-j
for t in tiny_models tiny_qwen35 tiny_deepseek4 tiny_sensenova tiny_nemotron tiny_nemochonk; do
  s=$(date +%s); nice /tmp/w2a-venv/bin/python tests/$t.py $OUT/t/tierlm-logits > $OUT/t/$t.log 2>&1; echo "$t rc=$? $(( $(date +%s)-s ))s" >> $OUT/summary.txt
done
if [ "$SET" = all ]; then
for t in tiny_flashnext tiny_flashnext_mtp tiny_deepseek tiny_gemma3 tiny_gemma4 tiny_inkling2; do
  s=$(date +%s); timeout 1500 nice /tmp/w2e-venv/bin/python tests/$t.py $OUT/u/tierlm-logits > $OUT/u/$t.log 2>&1; echo "$t rc=$? $(( $(date +%s)-s ))s" >> $OUT/summary.txt
done
fi
echo ALLDONE >> $OUT/summary.txt
