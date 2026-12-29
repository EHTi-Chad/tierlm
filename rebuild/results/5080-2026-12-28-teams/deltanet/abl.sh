# abl.sh: timing-only builds of the new scan with one part taken out each (TLM_G2_ABL bits), to see where a chunk's time goes
for a in "$@"; do echo "== ABL $a"; /c/dev/referee/deltanet/abl$a.exe 4096 20 11 t | grep -A2 "NEW scan, 3 stages, 32\|16 of the 32" | grep -v "^--\|NEW norm\|64 rows"; done
