# run.sh: Qwen4 as AMD's build would run it, on the 5080 (port 8048)
cd /c/dev/tierlm-rebuild; X=C:/dev/tierlm-rebuild/build-amdtest/tierlm-server.exe
N=$(cd /c/tierlm/models && ls unsloth/Qwen4-35B-A3B/*UD-Q4_K_M*00001* | head -1)
AMD="TIERLM_Q4X_NORM_WIDE=0 TIERLM_Q4X_LATE_PLE=0 TIERLM_Q4X_ROUTER2=0 TIERLM_KV_LAYERS_RAM=0"
export MODELS=C:/tierlm/models
for w in amd1 amd2 plain; do
  case $w in amd1) V="TIERLM_Q4X_TEST_AMD=1 $AMD";; amd2) V="TIERLM_Q4X_TEST_AMD=2 $AMD";; plain) V="";; esac
  echo "== $w"; python rebuild/referee/small-card.py C:/dev/referee/amd-check/$w $X prompts "$N" $V 2>&1 | cut -c1-900
  grep -iE 'a test:|matrix units|driver had failed|error' /c/dev/referee/amd-check/$w/log.txt | head -5
done
