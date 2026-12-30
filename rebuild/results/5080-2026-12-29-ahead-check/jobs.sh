# jobs.sh JOB: what one turn on the card runs (under lock.sh, by q.sh)
H=$(cd "$(dirname "$0")" && pwd); A=TIERLM_Q4X_PREFILL_AHEAD=1; S="bash $H/srv.sh"; R="bash $H/run.sh"
s8="TIERLM_VRAM_MB=8000 TIERLM_HOT=live"; s12="TIERLM_VRAM_MB=12000 TIERLM_HOT=live"; ML=TIERLM_Q4X_MEM_LOG=1
case $1 in
# 1. the server: codes (H, with one 60,000-token prompt), a continued chat (T), a second long prompt (L); users' settings
c16a) export PARTS=HTL; $S c16-off1; $S c16-on1 $A;;            c16b) export PARTS=HTL; $S c16-on2 $A; $S c16-off2;;
c8a) export PARTS=HTL VLIM=8000; $S c8-off1; $S c8-on1 $A;;     c8b) export PARTS=HTL VLIM=8000; $S c8-on2 $A; $S c8-off2;;
c12a) export PARTS=HTL VLIM=12000; $S c12-off1; $S c12-on1 $A;; c12b) export PARTS=HTL VLIM=12000; $S c12-on2 $A; $S c12-off2;;
# 1. the same greedy texts: no guessing, VRAM experts held
f16) export PARTS=HT FIXED=1; $S f16-off1; $S f16-on1 $A; $S f16-off2;;
f8) export PARTS=HT FIXED=1 VLIM=8000; $S f8-off1; $S f8-on1 $A; $S f8-off2;;
f12) export PARTS=HT FIXED=1 VLIM=12000; $S f12-off1; $S f12-on1 $A; $S f12-off2;;
# 2. replies of 800 tokens after a long prompt, card memory
r16a) export PARTS=R; $S r16-off1 $ML; $S r16-on1 $ML $A;;          r16b) export PARTS=R; $S r16-on2 $ML $A; $S r16-off2 $ML;;
r8a) export PARTS=R VLIM=8000; $S r8-off1 $ML; $S r8-on1 $ML $A;;   r8b) export PARTS=R VLIM=8000; $S r8-on2 $ML $A; $S r8-off2 $ML;;
# 4. tierlm-logits at 8 GB: 40 lengths, and speed
l8) $R l8-off $s8; $R l8-on $s8 $A; $R l8-onp $s8 $A TIERLM_Q4X_PREFILL_AHEAD_POISON=1; $R l8-skip $s8 $A TIERLM_Q4X_PREFILL_AHEAD_SKIP=1;;
p8) export REPS=3 LENS=1024,4096,16384,40000; $R p8-off1 $s8; $R p8-on1 $s8 $A; $R p8-on2 $s8 $A; $R p8-off2 $s8;;
# 5. a RAM pool, and one too small (experts on the SSD)
pool) P="TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=12500"; $R pool-off $P; $R pool-on $P $A;;
ssd) P="TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=8000"; $R ssd-off $P; $R ssd-on $P $A;;
ssds) P="TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=8000"; export PARTS=QH; $S ssds-on $P $A;;
# 7. lengths around 2,048 and 4,096 (where the path starts, where a piece ends), whole card and 8 GB
edge16) export LENS=2032,2040,2046,2047,2048,2049,2050,2064,2100,4080,4095,4096,4097,4100,4106,4112,4113,4200,6143,6144,6145,6160; $R e16-off TIERLM_HOT=live; $R e16-on TIERLM_HOT=live $A; $R e16-onp TIERLM_HOT=live $A TIERLM_Q4X_PREFILL_AHEAD_POISON=1; $R e16-off2 TIERLM_HOT=live;;
edge8) export LENS=2032,2040,2046,2047,2048,2049,2050,2064,2100,4080,4095,4096,4097,4100,4106,4112,4113,4200,6143,6144,6145,6160; $R e8-off $s8; $R e8-on $s8 $A; $R e8-onp $s8 $A TIERLM_Q4X_PREFILL_AHEAD_POISON=1; $R e8-off2 $s8;;
# 7. stopped halfway, then another; experts following between prompts
s16) export PARTS=SF; $S s16-on $A; $S s16-off;;
s8) export PARTS=SF VLIM=8000; $S s8-on $A; $S s8-off;;
m16) export PARTS=M CONN=2; $S m16-on $A; $S m16-off;;
*) echo "no job $1"; exit 2;;
esac
