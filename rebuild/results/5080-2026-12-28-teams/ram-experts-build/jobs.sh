# jobs.sh: what queue.sh runs, a function a lock (two loads each, three to five minutes). Settings: the card held to 8 and 12 GB and whole (the app's layout,
# VRAM experts following), and a RAM pool on the whole card (the measurement record's pool16c).
R=$(dirname "${BASH_SOURCE[0]}")
ON="TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=4"; P="TIERLM_Q4X_PREFILL_PROF=2"
s8="TIERLM_VRAM_MB=8000 TIERLM_HOT=live"; s12="TIERLM_VRAM_MB=12000 TIERLM_HOT=live"; s16="TIERLM_HOT=live"
pool="TIERLM_HOT=live TIERLM_TEST_PC_RAM_MB=31000,14000 TIERLM_RAM_POOL_MB=12500"
B0=/c/dev/referee/ramx/bin0
q36=C:/tierlm/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf
nc=C:/tierlm/models/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf
# -- the same reading? (acc.sh: the next-word chances at 40 prompt lengths; "on" without the timer, as the app runs; "onp" with it, whose lines show the new paths ran)
a1() { bash $R/acc.sh s8-off $s8; bash $R/acc.sh s8-on $s8 $ON; }
a2() { bash $R/acc.sh pool-off $pool; bash $R/acc.sh pool-on $pool $ON; }
a3() { bash $R/acc.sh s8-onp $s8 $P $ON; BIN=$B0 bash $R/acc.sh s8-bin0 $s8; }
a4() { bash $R/acc.sh pool-onp $pool $P $ON; BIN=$B0 bash $R/acc.sh pool-bin0 $pool; }
a5() { bash $R/acc.sh s12-off $s12; bash $R/acc.sh s12-on $s12 $ON; }
a6() { bash $R/acc.sh s16-off $s16; bash $R/acc.sh s16-on $s16 $ON; }
# a refusal: the 10th layer's request on the 8 GB card; the one request for everything on the whole card (then by layers); the pool's 3rd piece. Each switch alone
a7() { bash $R/acc.sh s8-fail10 $s8 $P $ON TIERLM_TEST_PIN_FAIL_AT=10; bash $R/acc.sh s16-fail1 $s16 $P $ON TIERLM_TEST_PIN_FAIL_AT=1; }
a8() { bash $R/acc.sh pool-fail3 $pool $P $ON TIERLM_TEST_PIN_FAIL_AT=3; bash $R/acc.sh s8-stage $s8 $P TIERLM_Q4X_PREFILL_STAGE=4; }
a9() { bash $R/acc.sh pool-pin $pool $P TIERLM_PIN_PARTS=1; bash $R/acc.sh pool-stage $pool $P TIERLM_Q4X_PREFILL_STAGE=4; }
# -- prompt speeds with stage times (the timer on): 1,024 / 4,096 / 16,384 tokens, two reads each after a first
p1() { bash $R/run.sh p-s8-off2 $s8 $P; bash $R/run.sh p-pool-off1 $pool $P; }
p2() { bash $R/run.sh p-pool-on1 $pool $P $ON; bash $R/run.sh p-pool-on2 $pool $P $ON; }
p3() { bash $R/run.sh p-pool-off2 $pool $P; bash $R/run.sh p-s12-off1 $s12 $P; }
p4() { bash $R/run.sh p-s12-on1 $s12 $P $ON; bash $R/run.sh p-s12-on2 $s12 $P $ON; }
p5() { bash $R/run.sh p-s12-off2 $s12 $P; bash $R/run.sh p-s16-off1 $s16 $P; }
p6() { bash $R/run.sh p-s16-on1 $s16 $P $ON; bash $R/run.sh p-s16-on2 $s16 $P $ON; }
p7() { bash $R/run.sh p-s16-off2 $s16 $P; bash $R/run.sh p-s8-pin $s8 $P TIERLM_PIN_PARTS=1; }
p8() { bash $R/run.sh p-s8-stage $s8 $P TIERLM_Q4X_PREFILL_STAGE=4; bash $R/run.sh p-pool-pin $pool $P TIERLM_PIN_PARTS=1; }
p9() { bash $R/run.sh p-pool-stage $pool $P TIERLM_Q4X_PREFILL_STAGE=4; bash $R/run.sh p-pool-room0 $pool $P $ON TIERLM_PIN_ROOM_MB=0; }
p10() { bash $R/run.sh p-s8-stage2 $s8 $P TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=2; bash $R/run.sh p-s8-stage8 $s8 $P TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=8; }
# -- whole prompts with the timer off, three reads each after a first: off, on, on, off
w1() { REPS=3 bash $R/run.sh w-s8-off1 $s8; REPS=3 bash $R/run.sh w-s8-on1 $s8 $ON; }
w2() { REPS=3 bash $R/run.sh w-s8-on2 $s8 $ON; REPS=3 bash $R/run.sh w-s8-off2 $s8; }
w3() { REPS=3 bash $R/run.sh w-pool-off1 $pool; REPS=3 bash $R/run.sh w-pool-on1 $pool $ON; }
w4() { REPS=3 bash $R/run.sh w-pool-on2 $pool $ON; REPS=3 bash $R/run.sh w-pool-off2 $pool; }
# -- replies after prompts, through the server (reply.py): the card held to 8 GB: off, on, on, off; the whole card: off, on
r1() { python $R/reply.py v8000-off1 8000; }
r2() { python $R/reply.py v8000-on1 8000 $ON; }
r3() { python $R/reply.py v8000-on2 8000 $ON; }
r4() { python $R/reply.py v8000-off2 8000; }
r5() { python $R/reply.py v0-off1 0; }
r6() { python $R/reply.py v0-on1 0 $ON; }
# -- other families through the same copy path: the next-word chances at 12 prompt lengths (2,060 to 4,810 tokens of long2.txt in each model's own tokens), off and on:
# Qwen3.6-35B-A3B Q6_K with the card held to 8 GB (experts in RAM), and NemoChonk UD-Q8_K_XL (58 GB: a RAM pool and the drive)
f1() { export LENS=$(seq -s, 2060 250 4900) TIERLM_TEXT=C:/dev/referee/qsa/long2.txt MODEL=$q36 NOTE=none; bash $R/acc.sh q36-off $s8; bash $R/acc.sh q36-on $s8 $P $ON; }
# (f2 as first written, NemoChonk without TIERLM_POOL_PREFILL=1, read its prompts 16 tokens at a time, which the change does not touch and which would have
# held the card for most of an hour: stopped by hand after 14 minutes. NemoChonk's prompts at once, the path the change is in, are behind that switch.)
f2() { :; }
f3() { export LENS=2060,3060,4096,4810 TIERLM_TEXT=C:/dev/referee/qsa/long2.txt MODEL=$nc NOTE=none; bash $R/acc.sh nc-off $s16 TIERLM_POOL_PREFILL=1 $P; bash $R/acc.sh nc-on $s16 TIERLM_POOL_PREFILL=1 $P $ON; }
# (the whole card's second pair, to make off, on, on, off)
r7() { python $R/reply.py v0-on2 0 $ON; }
r8() { python $R/reply.py v0-off2 0; }
# (NemoChonk's first length read differently off and on, the other three the same: is the first read after a load the same from start to start at all? Twice more each.)
f4() { export LENS=2060,3060 TIERLM_TEXT=C:/dev/referee/qsa/long2.txt MODEL=$nc NOTE=none; bash $R/acc.sh nc-off2 $s16 TIERLM_POOL_PREFILL=1 $P; bash $R/acc.sh nc-on2 $s16 TIERLM_POOL_PREFILL=1 $P $ON; }
f5() { export LENS=2060,3060 TIERLM_TEXT=C:/dev/referee/qsa/long2.txt MODEL=$nc NOTE=none; bash $R/acc.sh nc-off3 $s16 TIERLM_POOL_PREFILL=1 $P; bash $R/acc.sh nc-on3 $s16 TIERLM_POOL_PREFILL=1 $P $ON; }
# -- does it compile for every card? (no card used; the lock is held so the compile is not beside someone's timing)
c1() { cd /c/dev/tierlm-ramx && cmd //c "scripts\\check-cards.bat nvidia" > /c/dev/referee/ramx/cards-nvidia.txt 2>&1; echo "nvidia rc $?"; tail -2 /c/dev/referee/ramx/cards-nvidia.txt; }
c2() { cd /c/dev/tierlm-ramx && cmd //c "scripts\\check-cards.bat amd" > /c/dev/referee/ramx/cards-amd.txt 2>&1; echo "amd rc $?"; tail -2 /c/dev/referee/ramx/cards-amd.txt; }
