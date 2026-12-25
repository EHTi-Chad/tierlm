#!/bin/bash
# levels.sh FILTER [THREADS]: our engine against ggml's matching DLL at each processor level; prints only what is slower or wrong
cd /c/dev/tierlm-rebuild/build-release
for p in 4:icelake 3:skylakex 2:alderlake 1:haswell; do l=${p%%:*}; d=${p##*:}
  TLM_CPU_LEVEL=$l ./tierlm-cpu-check.exe ggml-cpu-$d.dll ${2:-1} $1 > /c/dev/referee/lv-$l.txt 2>&1
  echo "== level $l vs $d: $(tail -1 /c/dev/referee/lv-$l.txt); half of the rows are at least $(awk '/x  /{print $4+0}' /c/dev/referee/lv-$l.txt | sort -n | awk '{a[NR]=$1}END{print a[int((NR+1)/2)]}')x"
  awk '/x  /&&($4+0<0.95||/WRONG/||/inf\/nan/)' /c/dev/referee/lv-$l.txt | grep -v ^big | cut -c1-110
done
