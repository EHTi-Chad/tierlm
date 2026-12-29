# reply.sh TAG VRAM_LIMIT_MB [ENV=V ...]: reply.py with the four prompt switches on (ALL=0: off). Run it under lock.sh.
T=$1; L=$2; shift 2; cd /c/dev/referee/ahead
A=""; [ "${ALL:-1}" = 1 ] && A="TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_PREFILL_ATTN2=2 TIERLM_Q4X_PREFILL_GDN2=1 TIERLM_Q4X_PREFILL_I8=2"
python -X utf8 C:/dev/tierlm-rebuild/rebuild/results/5080-2026-12-28-teams/experts-ahead/reply.py $T $L TIERLM_Q4X_MEM_LOG=1 $A "$@"; echo "$T rc $?"
