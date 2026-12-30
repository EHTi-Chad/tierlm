cd /c/dev/tierlm-rebuild; O=C:/dev/referee/default-on; X=C:/dev/tierlm-rebuild/build-gate-cu12.9/tierlm-server.exe; export MODELS=G:/Models
Q=$MODELS/nvidia/Qwen4-35B-A3B-NVFP4/nvidia-Qwen4-35B.NVFP4.gguf; B=TIERLM_DRAFT_ADAPT=0,TIERLM_DRAFT_COST=0; Z=$(for s in GDN_ONE PLAN_FAST COMMIT_ASYNC TAPS_ONE ATTN_ONE GROUP PICKS; do printf ,TIERLM_Q4X_$s=0; done)
rm -rf $O/conns3; for s in off=$B$Z all=$B; do AB_WORK=$O/conns3 python rebuild/referee/conns.py $X $Q --conns 2 --rounds 4 --n 300 --ctx 65536 --set $s 2>&1 | grep -E "together|ERROR|loaded|FAILED"; done
mkdir -p $O/pic; sed "s#'C:/tierlm/models'#'G:/Models'#; s#^REPO=.*; U=#REPO='C:/dev/tierlm-rebuild'; U=#" rebuild/referee/picture.py > $O/picture-g.py
echo "== picture"; AB_WORK=$O/pic python $O/picture-g.py $X $Q dflash=true speculative=true 2>&1 | tail -8 | cut -c1-500
echo "== page"; TURN=20 node rebuild/referee/page-floor.mjs plain; echo "=== done3 $(date +%H:%M:%S)"
