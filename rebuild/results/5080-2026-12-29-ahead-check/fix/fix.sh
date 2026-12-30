# fix.sh JOB: the fix of experts sent ahead. "b" = the code before it (bin-before), "a" = the same code with it (bin-after). Under lock.sh, one job at a time.
H=$(cd "$(dirname "$0")" && pwd); S="bash $H/srv.sh"; R="bash $H/run.sh"; A=TIERLM_Q4X_PREFILL_AHEAD=1; O=TIERLM_Q4X_PREFILL_AHEAD=0
B=C:/dev/referee/ahead-fix/bin-before; F=C:/dev/referee/ahead-fix/bin-after
Q4K=C:/tierlm/models/unsloth/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
Q36=C:/tierlm/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf
s8="TIERLM_VRAM_MB=8000 TIERLM_HOT=live"
case $1 in
k1) export MODEL=$Q4K PARTS=HK; BIN=$B $S fk-b1 $A; BIN=$F $S fk-a1 $A;;
k2) export MODEL=$Q4K PARTS=HK; BIN=$F $S fk-a2 $A; BIN=$B $S fk-b2 $A;;
k3) export MODEL=$Q4K PARTS=HK; BIN=$F $S fk-a3 $A; BIN=$F $S fk-a4 $A;;
k4) export MODEL=$Q4K PARTS=HK; BIN=$F $S fk-dflt;;                                    # (no switch: must say nothing about it)
n1) export PARTS=HTK BIN=$F; $S fn-dflt1;;                                             # NVFP4, no switch: on by itself
n8) export PARTS=HTK BIN=$F VLIM=8000; $S fn8-dflt;;
n12) export PARTS=HTK BIN=$F VLIM=12000; $S fn12-dflt;;
nf) export PARTS=HT FIXED=1 BIN=$F; $S fnf-off $O; $S fnf-dflt;;                        # same greedy texts, off and on
l8) export BIN=$F; $R fl8-off $s8 $O; $R fl8-dflt $s8; $R fl8-poison $s8 TIERLM_Q4X_PREFILL_AHEAD_POISON=1;;
p8) export BIN=$F REPS=3 LENS=4096,40000; $R fp8-off1 $s8 $O; $R fp8-on1 $s8; $R fp8-on2 $s8; $R fp8-off2 $s8 $O;;
q36) export MODEL=$Q36 PARTS=Q BIN=$F; $S fq36-dflt;;
esac
