// tierlm engine, kernel library: attention's input products in one launch (TIERLM_Q4X_ATTN_ONE=1): the Q8_0 matrices (query and gate, keys, values) as
// k_wq8_tc2<Q8_0, D2> makes them, and the sparse attention's small float matrices (its queries and keys) as k_wgemv_epi makes them. The same operations for
// every number as in those two, so the same bits; only who does them, and when, differs.
//
// A block of 256 threads takes tiles of 16 rows of the Q8_0 matrices in turn. The grid seldom divides the tiles: the last blocks have one tile fewer. They
// take the float row pairs, a warp a pair, spread over all of them before any gets a second round; pairs left when their 8 warps are full go to every block.
#pragma once
#include "wtc.cuh"

namespace tlm {

struct AttnInArgs { WgemvEpiArgs q, f; };       // Q8_0, whole rows; float rows (parts 1)

template <int TF>
__global__ void TLM_LB1(256) k_attn_in(const AttnInArgs a) {
#if defined(TLM_HOST_EMU) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800)
    static_assert(IsFloat<TF>::v, "the second list is float weights");
    wtc2_run<T_Q8_0, true>(a.q);                // (lets the next launch in once its last weights are on their way)
    const int n = win_n(a.f.n_dev), G = (int) gridDim.x, b = (int) blockIdx.x, wid = (int) threadIdx.x / TLM_WS, warps = (int) blockDim.x / TLM_WS;
    const int lo = wepi_tiles(a.q) % G, L = G - lo, items = wepi_items(a.f), first = items < L * warps ? items : L * warps;
    const Tabs none{nullptr};
    if (b >= lo) {
        const int it = wid * L + (b - lo);
        if (it < first) wepi_item<TF>(a.f, it, n, none);
    }
    for (int it = first + wid * G + (G - 1 - b); it < items; it += warps * G) wepi_item<TF>(a.f, it, n, none);
#endif
}
static inline int attn_in_blocks(const AttnInArgs & a, int sms) { return wtc2_d2_blocks(a.q, sms); }

} // namespace tlm
