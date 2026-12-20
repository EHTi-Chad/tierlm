// tierlm engine, CPU kernels at level "avx2" (see kern.inc; built with this level's compiler flags only).
#define TLM_KNS k_avx2
#define TLM_KQ tlm_kq_avx2
#define TLM_K_AVX2 1
#include "kern.inc"
