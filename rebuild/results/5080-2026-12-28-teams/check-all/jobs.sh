# jobs.sh: what q.sh runs; a function is one turn on the card (a few loads).
H=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd); R="bash $H/run.sh"
P4="TIERLM_Q4X_PREFILL_BF16=1 TIERLM_Q4X_PREFILL_ATTN2=2 TIERLM_Q4X_PREFILL_GDN2=1 TIERLM_Q4X_PREFILL_I8=2"
SM="TIERLM_PIN_PARTS=1 TIERLM_Q4X_PREFILL_STAGE=4"
s8="TIERLM_VRAM_MB=8000 TIERLM_HOT=live"; s12="TIERLM_VRAM_MB=12000 TIERLM_HOT=live"; s16="TIERLM_HOT=live"
A7="IDS=C:/dev/referee/qsa/ids7k.txt"
# 1. the merged build: 118 lengths, all off and the four prompt switches on (the builders' settings: gdn2-i8o-engine/acc.sh)
a1() { env $A7 $R m-off; env $A7 $R m-all $P4; }
# 2. claim 1's speed, the builder's settings (gdn2-i8o-engine/base.sh): off, on, on, off
b1() { REPS=3 $R b-off1; REPS=3 $R b-on1 $P4; REPS=3 $R b-on2 $P4; REPS=3 $R b-off2; }
# 2 and 3. the card held to 8 and 12 GB and whole: nothing, the four prompt switches (p), the two small-card switches (s), all six (ps);
# 1,024 / 4,096 / 16,384 tokens, three repeat reads; order n p s ps, ps s p n
cx() { local n=$1 s="$2"; export REPS=3 LENS=1024,4096,16384; $R c$n-n1 $s; $R c$n-p1 $s $P4; $R c$n-s1 $s $SM; $R c$n-ps1 $s $P4 $SM; }
cy() { local n=$1 s="$2"; export REPS=3 LENS=1024,4096,16384; $R c$n-ps2 $s $P4 $SM; $R c$n-s2 $s $SM; $R c$n-p2 $s $P4; $R c$n-n2 $s; }
c8a() { cx 8 "$s8"; }; c8b() { cy 8 "$s8"; }; c12a() { cx 12 "$s12"; }; c12b() { cy 12 "$s12"; }; c16a() { cx 16 "$s16"; }; c16b() { cy 16 "$s16"; }
# 3. accuracy, 118 lengths, at each card size: nothing, the four prompt switches, all six (with the timer in a fourth run for the lines that show the paths ran)
dx() { local n=$1 s="$2"; export IDS=C:/dev/referee/qsa/ids7k.txt; $R d$n-n $s; $R d$n-p $s $P4; $R d$n-ps $s $P4 $SM; $R d$n-s $s $SM; }
d8() { dx 8 "$s8"; }; d12() { dx 12 "$s12"; }; d16() { dx 16 "$s16"; }
S="bash $H/srv.sh"; ALL="$P4 $SM"
# 4. memory after three loads and unloads, all six switches: the card held to 8 GB and whole; and with nothing on, to compare
k1() { N=3 VLIM=8000 $S leak8-all leak $ALL; N=3 VLIM=8000 $S leak8-off leak; N=3 $S leak16-all leak $ALL; N=3 $S leak16-off leak; }
# 5. the server, all six on and off: continued chats (B), two conversations at once (M, short texts so both are read in one pass, and long), a long prompt (C), replies (E)
e8a() { PARTS=BC VLIM=8000 $S chat8-off1 chat; PARTS=BC VLIM=8000 $S chat8-on1 chat $ALL; }
e8b() { PARTS=BC VLIM=8000 $S chat8-on2 chat $ALL; PARTS=BC VLIM=8000 $S chat8-off2 chat; }
e16a() { PARTS=BC $S chat16-off1 chat; PARTS=BC $S chat16-on1 chat $ALL; }
e16b() { PARTS=BC $S chat16-on2 chat $ALL; PARTS=BC $S chat16-off2 chat; }
m1() { CONN=2 PARTS=M MCHARS=3500 VLIM=8000 $S conn8s-on chat $ALL; CONN=2 PARTS=M VLIM=8000 $S conn8-on chat $ALL; CONN=2 PARTS=M MCHARS=3500 $S conn16s-on chat $ALL; CONN=2 PARTS=M $S conn16-on chat $ALL; }
r8a() { PARTS=E WARM=1 ROUNDS=2 VLIM=8000 $S rep8-off1 chat; PARTS=E WARM=1 ROUNDS=2 VLIM=8000 $S rep8-on1 chat $ALL; }
r8b() { PARTS=E WARM=1 ROUNDS=2 VLIM=8000 $S rep8-on2 chat $ALL; PARTS=E WARM=1 ROUNDS=2 VLIM=8000 $S rep8-off2 chat; }
r16a() { PARTS=E WARM=1 ROUNDS=2 $S rep16-off1 chat; PARTS=E WARM=1 ROUNDS=2 $S rep16-on1 chat $ALL; }
r16b() { PARTS=E WARM=1 ROUNDS=2 $S rep16-on2 chat $ALL; PARTS=E WARM=1 ROUNDS=2 $S rep16-off2 chat; }
# 7. past the tested range: a real text of 86,918 tokens (the earlier checker's ids-docs-raw.txt); the reader with nothing on and with the four prompt
# switches at the earlier 16 lengths and at lengths around 77,200; the reference (the prompt reader off, TIERLM_Q4X_PREFILL=0: 16 tokens at a time) in turns
DOC="IDS=C:/dev/referee/checker/ids-docs-raw.txt"; LL="$(seq -s, 20000 4400 86000),76400,76800,77000,77400,77600,78000,46400,64000"
g1() { env $DOC LENS=$LL $R docs-off; env $DOC LENS=$LL $R docs-all $P4; env $DOC LENS=$LL $R docs-off2; }
h1() { env $DOC LENS=76400,76800 $R ref-a TIERLM_Q4X_PREFILL=0; }
h2() { env $DOC LENS=77000,77400 $R ref-b TIERLM_Q4X_PREFILL=0; }
h3() { env $DOC LENS=77600,78000 $R ref-c TIERLM_Q4X_PREFILL=0; }
h4() { env $DOC LENS=20000,46400,64000 $R ref-d TIERLM_Q4X_PREFILL=0; }
# 6. other models. Llama 3.2 3B Q8_0 and Qwen3.8-9B Q8_0: the i8-families tester's lengths and exact answers; I8 off, 2, 1, and all six asked for
I=C:/dev/referee/i8-families/w
f1() { export NOTE=none MODEL=C:/dev/models/Llama-3.2-3B-Instruct-Q8_0.gguf IDS=$I/ids-llama.txt LENS=$(seq -s, 192 13 3091) TIERLM_SPEC_OFF=1
  $R llama-0; $R llama-2 TIERLM_Q4X_PREFILL_I8=2; $R llama-1 TIERLM_Q4X_PREFILL_I8=1; $R llama-all $ALL TIERLM_Q4X_PREFILL_PROF=2
  export REPS=3 LENS=2048,16384; $R llama-s0a; $R llama-s2a TIERLM_Q4X_PREFILL_I8=2; $R llama-s2b TIERLM_Q4X_PREFILL_I8=2; $R llama-s0b; }
f2() { export NOTE=none MODEL=C:/tierlm/models/empero-ai/Qwen3.8-9B-Distill-GGUF/Qwen3.8-9B-Q8_0.gguf IDS=$I/ids-q38.txt LENS=$(seq -s, 192 13 2389) TIERLM_SPEC_OFF=1
  $R q38-0; $R q38-2 TIERLM_Q4X_PREFILL_I8=2; $R q38-1 TIERLM_Q4X_PREFILL_I8=1; $R q38-all $ALL TIERLM_Q4X_PREFILL_PROF=2
  export REPS=3 LENS=2048,16384; $R q38-s0a; $R q38-s2a TIERLM_Q4X_PREFILL_I8=2; $R q38-s2b TIERLM_Q4X_PREFILL_I8=2; $R q38-s0b; }
# Qwen3.6-35B-A3B Q6_K (spills to RAM), the whole card, VRAM experts following: nothing, all six asked for (with the timer once: which paths ran)
q36() { export NOTE=none MODEL=C:/tierlm/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf IDS=$I/ids-q36.txt TIERLM_HOT=live; }
f3() { q36; export LENS=$(seq -s, 192 13 1297); $R q36-0; $R q36-all $ALL; $R q36-allp $ALL TIERLM_Q4X_PREFILL_PROF=2; }
f4() { q36; export REPS=3 LENS=2048,8192,16384; $R q36-s0a; $R q36-sAa $ALL; }
f5() { q36; export REPS=3 LENS=2048,8192,16384; $R q36-sAb $ALL; $R q36-s0b; }
# 4. a page-lock request refused midway, all six on (the builder's test switch): the 10th layer's on the card held to 8 GB, the one request on the whole card
x1() { export IDS=C:/dev/referee/qsa/ids7k.txt; $R x8-fail10 $s8 $ALL TIERLM_TEST_PIN_FAIL_AT=10 TIERLM_Q4X_PREFILL_PROF=2; $R x16-fail1 $s16 $ALL TIERLM_TEST_PIN_FAIL_AT=1 TIERLM_Q4X_PREFILL_PROF=2; }
# 4. lengths at the edges (shorter than 192, around a slice of 256 / 1,024, around a piece of 4,096, the last partial piece), all six on and nothing on
EDGE=17,33,100,191,192,193,255,256,257,300,511,512,513,1023,1024,1025,2047,2048,2049,4095,4096,4097,4111,4112,4113,4351,4352,4353,5000,6143,6999
x2() { export IDS=C:/dev/referee/qsa/ids7k.txt LENS=$EDGE; $R edge8-off $s8; $R edge8-all $s8 $ALL; $R edge16-off $s16; $R edge16-all $s16 $ALL; }
# (11:25: the other agent's turns are about ten minutes, so from here a turn of mine is several of the jobs above, about a quarter of an hour)
# (J1 as first written ran d12 in c12b's shell, with its REPS and LENS still set: d12 came out as four more timing runs and no accuracy files.
#  From J3 on each part runs in a shell of its own, and d12 is run again in J3.)
J1() { c12b; d12; }; J2() { (c16a); (c16b); }; J3() { (d12); (d16); (x1); }; J4() { (k1); }; J5() { (x2); (m1); }; J6() { (e8a); (e8b); }; J7() { (r8a); (r8b); }
J8() { (e16a); (r16a); }; J9() { (e16b); (r16b); }; J10() { (g1); }; J11() { (f1); (f2); }; J12() { (f3); (f4); (f5); }
# 5. pictures in a chat (part P of chat.py): all six on, the card held to 8 GB and whole; nothing on, whole
J13() { (PARTS=P VLIM=8000 $S pics8-on chat $ALL); (PARTS=P $S pics16-on chat $ALL); (PARTS=P $S pics16-off chat); }
# (12:13, the coordinator's change of scope: Qwen4 first and whole, then Qwen3.6; Llama, Qwen3.8 (J11), the pictures (J13) and the long sweep (g1, h3, h4) are dropped.)
# 7, narrowed: the default reader's other first word near 77,200 tokens: six lengths there (and three more the earlier checker had), nothing on and the four prompt
# switches; the reference (the prompt reader off) at the five new lengths
L6=20000,33200,55200,76400,76800,77000,77200,77400,77600
G() { (env $DOC LENS=$L6 $R docs-off); (env $DOC LENS=$L6 $R docs-all $P4); (env $DOC LENS=77600 $R ref-c TIERLM_Q4X_PREFILL=0); }
# the second model, Qwen3.6-35B-A3B Q6_K: accuracy and which paths ran (f3), prompt speed (f4, f5), and the server (srv36.py)
Q36="MODEL=C:/tierlm/models/lmstudio-community/Qwen3.6-35B-A3B-GGUF/Qwen3.6-35B-A3B-Q6_K.gguf DFLASH=0 PARTS=BCE WARM=1 LONGCHARS=60000"
K1() { (f3); (f4); }; K2() { (f5); (env $Q36 $S q36-off1 chat); }; K3() { (env $Q36 $S q36-on1 chat $ALL); (env $Q36 $S q36-on2 chat $ALL); }; K4() { (env $Q36 $S q36-off2 chat); }
# (at 12 GB one length of the 118, 4,106 tokens, read differently with the small-card switches on: from start to start, or the switches? Three starts each, four lengths)
T12() { export IDS=C:/dev/referee/qsa/ids7k.txt LENS=4049,4106,4110,4163; for i in 1 2 3; do $R t12-n$i $s12; $R t12-s$i $s12 $SM; done; }
# (12:57, to be done sooner: the whole card's second pair of server starts (e16b, r16b) is dropped; J9's turn is the 4,106-token question instead)
J9() { (T12); }
# (13:13: with two connections and the card held to 8 GB the load failed with all six on: the same with nothing on? and with each set alone?)
J6() { (CONN=2 PARTS=M MCHARS=3500 VLIM=8000 $S conn8s-off chat); (CONN=2 PARTS=M MCHARS=3500 VLIM=8000 $S conn8s-p chat $P4); (CONN=2 PARTS=M MCHARS=3500 VLIM=8000 $S conn8s-s chat $SM); (e8a); (e8b); }
