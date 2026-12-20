// tierlm engine, CPU kernels at level "avx512" (see kern.inc; built with this level's compiler flags only).
#define TLM_KNS k_avx512
#define TLM_KQ tlm_kq_avx512
#define TLM_K_AVX512 1
#include "kern.inc"
