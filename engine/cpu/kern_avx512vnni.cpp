// tierlm engine, CPU kernels at level "avx512vnni" (see kern.inc; built with this level's compiler flags only).
#define TLM_KNS k_avx512vnni
#define TLM_KQ tlm_kq_avx512vnni
#define TLM_K_AVX512VNNI 1
#include "kern.inc"
