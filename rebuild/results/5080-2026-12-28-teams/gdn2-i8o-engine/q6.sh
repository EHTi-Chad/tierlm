# q6.sh: after the AMD compile: OLMoE Q4_K_M, old kernels against TIERLM_Q4X_PREFILL_I8=2 (the tiles with scale and offset), =1 beside them
H=$(cd "$(dirname "$0")" && pwd); cd $H
while ps -ef | grep -v grep | grep -q "bash q5.sh"; do sleep 5; done   # (one queue at a time)
I=TIERLM_Q4X_PREFILL_I8
bash q.sh 6 "ident2 o-off $I=0 + ident2 o-i2 $I=2 + ident2 o-i1 $I=1"
