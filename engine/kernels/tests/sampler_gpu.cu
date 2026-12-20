// The device sampler on a real card against the host sampler: tests/sampler_emu.cpp's cases, each job run on the GPU.
//
//     sampler_gpu [cases]       (build: tests/sampler_check.sh gpu, needs nvcc and a card; or hipcc with -DTLM_HIP)
//
// Not run yet: no GPU where it was written. Exit 0 = all equal.
#define SMP_ON_GPU 1
#include "sampler_emu.cpp"
