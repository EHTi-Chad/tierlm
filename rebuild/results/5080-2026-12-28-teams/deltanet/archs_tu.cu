// the new header as the engine would include it, with one use of each kernel: compile only (archs.bat)
#include <cuda_runtime.h>
#include <cstdint>
#include "gpu.h"
#include "kcommon.cuh"
#include "mma_rows.cuh"
#include "prefill_gdn.cuh"
#include "gdn_tc.cuh"
#include "prefill_gdn2.cuh"
#if defined(TLM_HAS_GDN2)
using namespace tlm;
void use(const PfGdn2Args & a, cudaStream_t st) {
    k_pf_gdn2_prep<<<dim3(a.Hk, gdn2_chunks(a.n)), 256, 0, st>>>(a);
    k_pf_gdn2_scan<3, 32, true><<<dim3(a.Hv, 4), 128, gdn2_smem(32, 3), st>>>(a);
    k_pf_gdn2_scan<3, 64, false><<<dim3(a.Hv, 2), 256, gdn2_smem(64, 3), st>>>(a);
    k_pf_gdn2_norm<<<(a.n * a.Hv + 7) / 8, 256, 0, st>>>(a.o, a.o_stride, a.raw, a.raw_stride, a.dt, (A8g *) a.qk, 0, 1, a.eps, a.Hv, a.n);
}
#endif
#if !defined(TLM_HAS_GDN2)
#pragma message("no GDN2 for this target")
#endif
int main() { return 0; }
