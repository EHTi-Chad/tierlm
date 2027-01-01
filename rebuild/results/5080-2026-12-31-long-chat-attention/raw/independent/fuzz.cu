// independent fuzz: k_attn against k_attn_w. fuzz SEED CASES
#include "C:/dev/tierlm-rebuild/engine/kernels/attn.cuh"
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
#include <cmath>
using namespace tlm;
#define CK(x) do { auto e_ = (x); if ((int) e_ != 0) { std::printf("ERROR %d at line %d: %s\n", (int) e_, __LINE__, #x); std::exit(2); } } while (0)
__global__ void poison(uint32_t v) { __shared__ uint32_t s[11000]; for (int i = threadIdx.x; i < 11000; i += blockDim.x) ((volatile uint32_t *) s)[i] = v; __syncthreads(); if (((volatile uint32_t *) s)[blockIdx.x % 11000] != v) __trap(); }
// memory whose last byte is the last mapped one: a read past the end faults
struct Edge { CUdeviceptr va = 0; size_t cap = 0; CUmemGenericAllocationHandle h; 
    uint8_t * at(size_t n) { return (uint8_t *) (va + cap - n); }
    void make(size_t n) { CUmemAllocationProp p{}; p.type = CU_MEM_ALLOCATION_TYPE_PINNED; p.location.type = CU_MEM_LOCATION_TYPE_DEVICE; size_t g; CK(cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM)); cap = (n + g - 1) / g * g; CK(cuMemAddressReserve(&va, cap + 64 * g, 0, 0, 0)); CK(cuMemCreate(&h, cap, &p, 0)); CK(cuMemMap(va, cap, 0, h, 0)); CUmemAccessDesc d{}; d.location = p.location; d.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; CK(cuMemSetAccess(va, cap, &d, 1)); } };
static const size_t KB = 400u << 20, PB = 600u << 20;
static Edge ek, ev; static uint8_t * hk, * hv; static float * o[2], * dq; static int * di; static cudaStream_t s; static std::mt19937 r;
static int R(int a, int b) { return std::uniform_int_distribution<int>(a, b)(r); }
template <int HD, int KV, int GM> static bool one(int id, const char * kvn) {
    const int G = R(1, GM), NKV = R(1, 8), NH = G * NKV; const int64_t hb = kv_row_bytes(KV, HD), extra = R(0, 3) == 0 ? 64 * R(1, 3) : 0, kc = hb * NKV + extra, vc = hb * NKV + (R(0, 3) == 0 ? 128 : 0);
    const int splits[] = {1, 5, 32, 32, 32, 84, 84, 60, 170, 170, 512}; const int S = splits[R(0, 10)]; const int mc = S == 32 ? 0 : R(0, 3) ? 64 : 0;
    const int W = R(0, 2) ? R(1, 16) : 1, n = R(0, 3) ? W : R(1, W);
    int Lm = 0; switch (R(0, 6)) { case 0: Lm = R(1, 40); break; case 1: Lm = 32 * S + R(-2, 2); break; case 2: Lm = 64 * S + R(-2, 2); break; case 3: Lm = 64 * R(1, 60) + R(-1, 1); break; case 4: Lm = R(1, 3000); break; default: Lm = R(3000, 30000); }
    Lm = std::max(1, Lm); const bool sparse = R(0, 2) == 0; const int RR = sparse ? (1 << R(0, 5)) : R(0, 1) ? 1 : 4, top = R(4, 512);
    std::vector<int> pos(16), base(16), info(32), sel(16 * top); int cells = 0; const bool seq = R(0, 1);
    for (int c = 0; c < 16; ++c) {
        pos[c] = std::max(0, seq ? Lm - 1 + c : Lm - 1 - R(0, std::min(Lm - 1, 500))); base[c] = seq ? 0 : R(0, 300) * 7;
        const int nb = (pos[c] + 1) / RR; info[2 * c] = sparse && nb > top; info[2 * c + 1] = info[2 * c] ? top * RR + (pos[c] - nb * RR + 1) : pos[c] + 1;
        if (nb > top) { std::vector<int> a(nb); for (int i = 0; i < nb; ++i) a[i] = i; std::shuffle(a.begin(), a.end(), r); std::sort(a.begin(), a.begin() + top); std::copy(a.begin(), a.begin() + top, sel.begin() + c * top); }
        if (c < n) cells = std::max(cells, base[c] + pos[c] + 1);
    }
    const size_t kb = (size_t) cells * kc, vb = (size_t) cells * vc; const size_t no = (size_t) W * NH * S * HD, nm = (size_t) W * NH * S;
    if (kb > KB || vb > KB || (no + 2 * nm) * 4 > PB) return one<HD, KV, GM>(id, kvn);
    const int style = R(0, 3);       // 0: any bytes (NaN, Inf, extremes too); 1-2: sane; 3: sane with a few wild numbers
    auto fill = [&](uint8_t * p, size_t nb) {
        uint32_t x = r() | 1; auto rn = [&] { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
        if (style == 0 && KV != KV_F16 && KV != KV_F32) { for (size_t i = 0; i + 1 < nb; i += 2) *(uint16_t *) (p + i) = (uint16_t) rn(); return; }
        if (KV == KV_F16) for (size_t i = 0; i + 1 < nb; i += 2) *(uint16_t *) (p + i) = style == 0 ? (uint16_t) rn() : style == 3 && rn() % 50021 == 0 ? (uint16_t) (rn() % 2 ? 0x7c00 : 0x7e01) : (uint16_t) ((rn() & 0x83ff) | (rn() % 7 + 10) << 10);
        else if (KV == KV_F32) for (size_t i = 0; i + 3 < nb; i += 4) *(uint32_t *) (p + i) = style == 0 ? rn() : style == 3 && rn() % 50021 == 0 ? 0x7f800000u : ((rn() & 0x807fffffu) | (rn() % 9 + 120) << 23);
        else { for (size_t i = 0; i + 1 < nb; i += 2) *(uint16_t *) (p + i) = (uint16_t) rn(); const int B = KV == KV_Q8_0 ? 34 : 18; const size_t cell = p == hk ? kc : vc; for (size_t c = 0; c < nb; c += cell) for (size_t b = 0; b + B <= (size_t) hb * NKV; b += B) *(uint16_t *) (p + c + b) = style == 3 && rn() % 50021 == 0 ? 0x7c00 : (uint16_t) ((rn() & 0x83ff) | (rn() % 5 + 6) << 10); }
    };
    fill(hk, kb); fill(hv, vb);
    std::vector<float> q((size_t) 16 * NH * HD); std::normal_distribution<float> nd; const float amp = R(0, 4) ? 1.0f : 30.0f; for (auto & x : q) x = amp * nd(r); if (style == 0) q[R(0, (int) q.size() - 1)] = INFINITY;
    CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    const bool host = R(0, 5) == 0; uint8_t * k = host ? hk : ek.at(kb), * v = host ? hv : ev.at(vb);
    if (!host) { CK(cudaMemcpy(k, hk, kb, cudaMemcpyHostToDevice)); CK(cudaMemcpy(v, hv, vb, cudaMemcpyHostToDevice)); }
    if ((uintptr_t) k % 4 || (uintptr_t) v % 4) { k = hk; v = hv; }
    std::vector<int> I; I.insert(I.end(), pos.begin(), pos.end()); I.insert(I.end(), base.begin(), base.end()); I.insert(I.end(), info.begin(), info.end()); I.push_back(n); I.insert(I.end(), sel.begin(), sel.end());
    CK(cudaMemcpy(di, I.data(), I.size() * 4, cudaMemcpyHostToDevice));
    AttArgs a; std::memset(&a, 0, sizeof a); a.q = dq; a.q_stride = NH * HD; a.k_cache = k; a.v_cache = v; a.k_cell = kc; a.v_cell = vc; a.n_head = NH; a.n_kv = NKV; a.scale = 1.0f / std::sqrt((float) HD); a.R = RR; a.pos = di; a.base_c = seq && R(0, 1) ? nullptr : di + 16; a.n_dev = di + 64; a.split = S == 32 && R(0, 1) ? 0 : S; a.min_chunk = mc; a.group = R(0, 1); if (sparse) { a.info = di + 32; a.sel = di + 65; a.sel_stride = top; }
    std::vector<uint32_t> h[2];
    for (int w = 0; w < 2; ++w) {
        CK(cudaMemset(o[w], 0xCD, (no + 2 * nm) * 4 + 4096)); a.part_o = o[w]; a.part_m = o[w] + no; a.part_l = o[w] + no + nm;
        poison<<<400, 256, 0, s>>>(w ? 0x7fc00000u : 0x42f00000u);
        const dim3 g(NKV, S, W), t(256); if (w == 0) k_attn<HD, KV><<<g, t, 0, s>>>(a); else k_attn_w<HD, KV, GM><<<g, t, 0, s>>>(a); CK(cudaStreamSynchronize(s));
        h[w].resize(no + 2 * nm + 1024); CK(cudaMemcpy(h[w].data(), o[w], h[w].size() * 4, cudaMemcpyDeviceToHost));
    }
    size_t bad = 0, written = 0, nan = 0, first = 0; for (size_t i = 0; i < h[0].size(); ++i) { if (h[0][i] != h[1][i]) { if (!bad) first = i; ++bad; } written += h[0][i] != 0xCDCDCDCDu; float f; std::memcpy(&f, &h[0][i], 4); nan += f != f; }
    const bool big = written == 0; if (bad || big) std::printf("case %d %s HD %d GM %d G %d NKV %d L %d S %d mc %d W %d n %d sparse %d style %d host %d: %zu of %zu differ, first %zu, written %zu\n", id, kvn, HD, GM, G, NKV, Lm, S, mc, W, n, sparse, style, host, bad, h[0].size(), first, written);
    static size_t tot = 0, tn = 0; tot += written; tn += nan; if (id % 100 == 99) std::printf("  %d cases, %zu M numbers compared, %zu NaN\n", id + 1, tot >> 20, tn), std::fflush(stdout);
    return !bad && !big;
}
int main(int c, char ** v) {
    r.seed(std::atoi(v[1])); const int N = std::atoi(v[2]); CK(cudaSetDevice(0)); void * tmp; CK(cudaMalloc(&tmp, 16)); CK(cudaStreamCreate(&s));
    ek.make(KB); ev.make(KB); CK(cudaHostAlloc((void **) &hk, KB, 0)); CK(cudaHostAlloc((void **) &hv, KB, 0)); for (auto & x : o) CK(cudaMalloc((void **) &x, PB + 8192)); CK(cudaMalloc((void **) &dq, 16u * 64 * 256 * 4)); CK(cudaMalloc((void **) &di, (65 + 16 * 512) * 4));
    int bad = 0, cnt[16] = {}; for (int i = 0; i < N; ++i) { const int t = i % 16; bool ok = true; ++cnt[t]; switch (t) {
#define T(n, HD, KV, GM) case n: ok = one<HD, KV, GM>(i, #KV); break;
        T(0,128,KV_F16,4) T(1,128,KV_Q8_0,4) T(2,128,KV_Q4_0,4) T(3,128,KV_F32,4) T(4,256,KV_F16,4) T(5,256,KV_Q8_0,4) T(6,256,KV_Q4_0,4) T(7,256,KV_F32,4)
        T(8,128,KV_F16,8) T(9,128,KV_Q8_0,8) T(10,128,KV_Q4_0,8) T(11,128,KV_F32,8) T(12,256,KV_F16,8) T(13,256,KV_Q8_0,8) T(14,256,KV_Q4_0,8) T(15,256,KV_F32,8) } bad += !ok; }
    std::printf("%d cases, %d bad\n", N, bad); return bad != 0;
}
