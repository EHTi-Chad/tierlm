cd /c/dev/referee/replies-kern
for s in 11 12 13 14; do bash lock.sh kernel-builder ./gdnmid_gpu.exe 40 $s; done > runs.txt 2>&1
