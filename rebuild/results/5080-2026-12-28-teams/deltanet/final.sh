# final.sh: one card job: the refresh-period variants (short), then the whole test of the header as it stands
bash /c/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/deltanet/fresh.sh 1 2 8
echo "== the test as delivered"
/c/dev/referee/deltanet/gdn2_gpu.exe 4096 20
