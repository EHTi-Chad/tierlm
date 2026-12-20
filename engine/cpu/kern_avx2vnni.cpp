// tierlm engine, CPU kernels at level "avx2vnni" (see kern.inc; built with this level's compiler flags only).
#define TLM_KNS k_avx2vnni
#define TLM_KQ tlm_kq_avx2vnni
#define TLM_K_AVX2VNNI 1
#include "kern.inc"
