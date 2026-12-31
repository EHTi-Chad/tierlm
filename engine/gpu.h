// tierlm engine: the GPU runtime and device primitives the kernels use, for NVIDIA (CUDA) and AMD (ROCm/HIP) from one
// source. No other library: build with nvcc (CUDA), hipcc / clang -x hip (TLM_HIP), or as plain C++ with TLM_HOST_EMU
// (tests on a machine without a GPU: kernel bodies run lane by lane on the CPU).
//
// What is here:
//   runtime names        cuda* spelled once, mapped to hip* on AMD
//   wave size            TLM_WS (32: NVIDIA, RDNA3/4 wave32); a wave64 build must say so (-DTLM_WS=64)
//   integer dots         tlm_dp4a (dp4a / v_dot4 sudot4), tlm_perm8 + tlm_lut16 (16-entry byte tables in registers)
//   lanes                tlm_shfl_xor / tlm_shfl / tlm_ballot / tlm_warp_sum / tlm_warp_max (no masks at call sites)
//   dependent launch     tlm_pdl_wait / tlm_pdl_trigger in kernels, tlm_launch on the host (sm_90+: programmatic
//                        dependent launch; elsewhere a plain launch and no-ops)
//   async copies         tlm_cp_async16 / tlm_cp_async_commit / tlm_cp_async_wait<N> (sm_80+: cp.async; else plain
//                        copies); sm_90+: tlm_bulk_g2s + mbarrier helpers (TLM_HAS_BULK)
//   tensor cores         one int8 tile product, C[16x16] (int32) += A[16x32] * B[16x32]^T, both K-contiguous:
//                        mma.sync m16n8k32 on sm_80+, m8n8k16 on sm_75, WMMA iu8 on gfx11 / gfx12 (TLM_HAS_MMA_I8);
//                        one f16 tile MMA with f32 sums (m16n8k16 sm_80+, m16n8k8 sm_75, WMMA f16 gfx11 / gfx12: TLM_HAS_MMA_F16)
#pragma once

#if defined(TLM_HOST_EMU)
#include <cstdint>
#include <cstring>
#include <cmath>
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __constant__
#define __shared__
#define __align__(n) alignas(n)
struct int4 { int x, y, z, w; };
struct uint2 { unsigned x, y; };
typedef uint16_t __half;
typedef uint16_t tlm_bf16;
#elif defined(TLM_HIP) || defined(__HIP_PLATFORM_AMD__)
#ifndef TLM_HIP
#define TLM_HIP 1
#endif
#if defined(TLM_HIP_SHIM)
#include "kernels/tests/hip_shim.h"      // compile checks without ROCm installed (clang -x hip -nogpuinc)
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#endif
#define cudaError_t                 hipError_t
#define cudaSuccess                 hipSuccess
#define cudaStream_t                hipStream_t
#define cudaEvent_t                 hipEvent_t
#define cudaGraph_t                 hipGraph_t
#define cudaGraphExec_t             hipGraphExec_t
#define cudaMalloc                  hipMalloc
#define cudaMallocHost              hipHostMalloc
#define cudaHostAlloc               hipHostMalloc
#define cudaHostAllocMapped         hipHostMallocMapped
#define cudaHostGetDevicePointer    hipHostGetDevicePointer
#define cudaFree                    hipFree
#define cudaFreeHost                hipHostFree
#define cudaMemcpy                  hipMemcpy
#define cudaMemcpyAsync             hipMemcpyAsync
#define cudaMemset                  hipMemset
#define cudaMemsetAsync             hipMemsetAsync
#define cudaMemcpyHostToDevice      hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost      hipMemcpyDeviceToHost
#define cudaMemcpyDeviceToDevice    hipMemcpyDeviceToDevice
#define cudaStreamCreateWithFlags   hipStreamCreateWithFlags
#define cudaStreamNonBlocking       hipStreamNonBlocking
#define cudaStreamDestroy           hipStreamDestroy
#define cudaStreamSynchronize       hipStreamSynchronize
#define cudaStreamWaitEvent         hipStreamWaitEvent
#define cudaStreamBeginCapture      hipStreamBeginCapture
#define cudaStreamEndCapture        hipStreamEndCapture
#define cudaStreamCaptureModeRelaxed hipStreamCaptureModeRelaxed
#define cudaEventCreateWithFlags    hipEventCreateWithFlags
#define cudaEventDisableTiming      hipEventDisableTiming
#define cudaEventRecord             hipEventRecord
#define cudaEventQuery              hipEventQuery
#define cudaEventDestroy            hipEventDestroy
#define cudaEventCreate             hipEventCreate
#define cudaEventElapsedTime        hipEventElapsedTime
#define cudaErrorNotReady           hipErrorNotReady
#define cudaErrorInvalidValue       hipErrorInvalidValue
#define cudaErrorMemoryAllocation   hipErrorOutOfMemory
#define cudaGraphInstantiate        hipGraphInstantiate
#define cudaGraphLaunch             hipGraphLaunch
#define cudaGraphDestroy            hipGraphDestroy
#define cudaGraphExecDestroy        hipGraphExecDestroy
#define cudaGetLastError            hipGetLastError
#define cudaGetErrorString          hipGetErrorString
#define cudaSetDevice               hipSetDevice
#define cudaGetDevice               hipGetDevice
#define cudaGetDeviceCount          hipGetDeviceCount
#define cudaMemGetInfo              hipMemGetInfo
#define cudaDeviceGetAttribute      hipDeviceGetAttribute
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrWarpSize         hipDeviceAttributeWarpSize
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount
#define cudaFuncSetAttribute        hipFuncSetAttribute
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaDeviceSynchronize       hipDeviceSynchronize
typedef __hip_bfloat16 tlm_bf16;
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
typedef __nv_bfloat16 tlm_bf16;
#endif

#if !defined(TLM_HOST_EMU)
#include <cstdint>
#include <cstdio>
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Wave size. Every target runs 32 lanes: NVIDIA, and RDNA3/4 which hipcc builds wave32 by default. A wave64 build
// (-mwavefrontsize64) must pass -DTLM_WS=64; otherwise it stops here instead of computing wrong reductions. On the host,
// tlm_check_wave() compares the device's warp size with TLM_WS before any kernel runs (newer ROCm no longer makes
// warpSize a compile-time constant, so the compile-time check only works where the compiler still says).
#ifndef TLM_WS
#define TLM_WS 32
#endif
// (device passes only: clang defines __AMDGCN_WAVEFRONT_SIZE as 64 on the host pass of every HIP compile)
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && (__AMDGCN_WAVEFRONT_SIZE != TLM_WS)
#error "this HIP build's wave size differs from TLM_WS: build wave32 (-mno-wavefrontsize64) or pass -DTLM_WS=64"
#endif
#if TLM_WS != 32 && TLM_WS != 64
#error "TLM_WS must be 32 or 64"
#endif

#if !defined(TLM_HOST_EMU) && !defined(TLM_HIP_SHIM)
static inline bool tlm_check_wave(int device) {
    int ws = 0;
    if (cudaDeviceGetAttribute(&ws, cudaDevAttrWarpSize, device) != cudaSuccess) return false;
    return ws == TLM_WS;
}
#endif

#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#define TLM_DEVICE_PASS 1                // compiling device code for a real GPU
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Integer dots and byte tables

// 4 signed bytes times 4 signed bytes, summed into c (dp4a / v_dot4)
static __device__ __forceinline__ int tlm_dp4a(int a, int b, int c) {
#if defined(TLM_HOST_EMU)
    const int8_t * x = (const int8_t *) &a, * y = (const int8_t *) &b;
    return c + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
#elif defined(TLM_HIP)
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    const int8_t * x = (const int8_t *) &a, * y = (const int8_t *) &b;
    return c + x[0] * y[0] + x[1] * y[1] + x[2] * y[2] + x[3] * y[3];
#endif
#else
    return __dp4a(a, b, c);
#endif
}

// Byte select: result byte k = byte (sel byte k, 0..7) of the 8-byte value hi:lo. Selector bytes must be 0..7.
static __device__ __forceinline__ uint32_t tlm_perm8(uint32_t lo, uint32_t hi, uint32_t sel) {
#if defined(TLM_HOST_EMU) || !defined(TLM_DEVICE_PASS)
    const uint64_t v = (uint64_t) lo | ((uint64_t) hi << 32);
    uint32_t r = 0;
    for (int k = 0; k < 4; ++k) r |= (uint32_t) ((v >> (8 * ((sel >> (8 * k)) & 7))) & 0xff) << (8 * k);
    return r;
#elif defined(TLM_HIP)
    return __builtin_amdgcn_perm(hi, lo, sel);      // v_perm_b32: selector 0..3 picks from the second source, 4..7 the first
#else
    const uint32_t s = (sel & 0x7) | ((sel >> 4) & 0x70) | ((sel >> 8) & 0x700) | ((sel >> 12) & 0x7000);
    return __byte_perm(lo, hi, s);                  // prmt: one selector nibble a byte
#endif
}

// A 16-entry signed-byte table held in 4 registers (t0 = entries 0..3, ..., t3 = 12..15): looks up 4 indices (bytes
// 0..15) at once. Two byte selects and a blend, no memory access, so lanes with different indices never serialise.
static __device__ __forceinline__ int tlm_lut16(uint32_t idx, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t s = idx & 0x07070707u;
    const uint32_t lo = tlm_perm8(t0, t1, s), hi = tlm_perm8(t2, t3, s);
    const uint32_t m = ((idx >> 3) & 0x01010101u) * 0xffu;          // 0xff in the bytes whose index is 8..15
    return (int) ((lo & ~m) | (hi & m));
}

// ---------------------------------------------------------------------------------------------------------------------
// Lanes: shuffles, ballots, reductions. Every call site is written as if all TLM_WS lanes are converged (the kernels
// here never shuffle inside divergent branches). CUDA uses the *_sync forms with a full mask; HIP uses the plain forms,
// which every ROCm release has (the *_sync forms need a recent ROCm and a 64-bit mask).
#if !defined(TLM_HOST_EMU)
template <typename T>
static __device__ __forceinline__ T tlm_shfl_xor(T v, int lane_mask, int width = TLM_WS) {
#if defined(TLM_HIP)
    return __shfl_xor(v, lane_mask, width);
#else
    return __shfl_xor_sync(0xffffffffu, v, lane_mask, width);
#endif
}
template <typename T>
static __device__ __forceinline__ T tlm_shfl(T v, int src_lane, int width = TLM_WS) {
#if defined(TLM_HIP)
    return __shfl(v, src_lane, width);
#else
    return __shfl_sync(0xffffffffu, v, src_lane, width);
#endif
}
static __device__ __forceinline__ uint64_t tlm_ballot(bool p) {      // bit i = lane i (64 bits so wave64 fits)
#if defined(TLM_HIP)
    return (uint64_t) __ballot(p);
#else
    return (uint64_t) __ballot_sync(0xffffffffu, p);
#endif
}
static __device__ __forceinline__ int tlm_lane() {
#if defined(TLM_HIP)
    return (int) (threadIdx.x % TLM_WS);
#else
    return (int) (threadIdx.x & 31);
#endif
}
// Sum / max over groups of WIDTH lanes (WIDTH a power of two <= TLM_WS). Butterfly order: every lane of a group gets
// the same, bit-for-bit, and the order is fixed (o = WIDTH/2, ..., 1), so results never depend on timing.
template <int WIDTH = TLM_WS>
static __device__ __forceinline__ float tlm_warp_sum(float v) {
#pragma unroll
    for (int o = WIDTH / 2; o > 0; o >>= 1) v += tlm_shfl_xor(v, o, WIDTH);
    return v;
}
template <int WIDTH = TLM_WS>
static __device__ __forceinline__ int tlm_warp_sum(int v) {
#pragma unroll
    for (int o = WIDTH / 2; o > 0; o >>= 1) v += tlm_shfl_xor(v, o, WIDTH);
    return v;
}
template <int WIDTH = TLM_WS>
static __device__ __forceinline__ float tlm_warp_max(float v) {
#pragma unroll
    for (int o = WIDTH / 2; o > 0; o >>= 1) v = fmaxf(v, tlm_shfl_xor(v, o, WIDTH));
    return v;
}
#else
// Host emulation: the same butterfly over an array of one value a lane (v[lane]); afterwards every lane holds the
// group's result exactly as the GPU computes it.
template <int WIDTH = TLM_WS, typename T>
static inline void tlm_emu_warp_sum(T * v) {
    for (int o = WIDTH / 2; o > 0; o >>= 1) {
        T n[TLM_WS];
        for (int l = 0; l < TLM_WS; ++l) n[l] = v[l] + v[(l & ~(WIDTH - 1)) | ((l ^ o) & (WIDTH - 1))];
        for (int l = 0; l < TLM_WS; ++l) v[l] = n[l];
    }
}
template <int WIDTH = TLM_WS>
static inline void tlm_emu_warp_max(float * v) {
    for (int o = WIDTH / 2; o > 0; o >>= 1) {
        float n[TLM_WS];
        for (int l = 0; l < TLM_WS; ++l) n[l] = std::fmax(v[l], v[(l & ~(WIDTH - 1)) | ((l ^ o) & (WIDTH - 1))]);
        for (int l = 0; l < TLM_WS; ++l) v[l] = n[l];
    }
}
#endif

// fused multiply-add spelled the same on every side, so host emulation rounds exactly like the GPU
static __device__ __forceinline__ float tlm_fma(float a, float b, float c) {
#if defined(TLM_HOST_EMU)
    return std::fma(a, b, c);
#else
    return fmaf(a, b, c);
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// Programmatic dependent launch (sm_90+, so sm_120 among the targets). A kernel launched with tlm_launch(..., pdl=true)
// may start while the previous kernel in the stream finishes; it must call tlm_pdl_wait() before reading anything the
// previous kernel writes (weights, being constant, may be fetched before it). tlm_pdl_trigger() lets the next kernel
// start early. Elsewhere both are no-ops and tlm_launch is a plain launch, so the same code is right everywhere.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define TLM_HAS_PDL 1
#endif
static __device__ __forceinline__ void tlm_pdl_wait() {
#if defined(TLM_HAS_PDL)
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
static __device__ __forceinline__ void tlm_pdl_trigger() {
#if defined(TLM_HAS_PDL)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

#if !defined(TLM_HOST_EMU) && !defined(TLM_HIP_SHIM) && !defined(TLM_NO_LAUNCH)     // (TLM_NO_LAUNCH: device-only checks)
// cc_major: the device's compute capability major (cudaDevAttrComputeCapabilityMajor), read once by the caller.
template <typename... KArgs, typename... Args>
static inline cudaError_t tlm_launch(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                                     bool pdl, int cc_major, Args... args) {
#if !defined(TLM_HIP)
    if (pdl && cc_major >= 9) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = stream;
        cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at; cfg.numAttrs = 1;
        return cudaLaunchKernelEx(&cfg, kernel, static_cast<KArgs>(args)...);
    }
#endif
    (void) pdl; (void) cc_major;
#if defined(TLM_HIP)
    // (an error left by an earlier call would be taken for this launch's: said once, not blamed on it)
    if (const cudaError_t old = cudaGetLastError(); old != cudaSuccess) {
        static bool told = false;
        if (!told) { told = true; std::fprintf(stderr, "engine: an earlier call to AMD's driver had failed: %s\n", cudaGetErrorString(old)); }
    }
#endif
    kernel<<<grid, block, smem, stream>>>(static_cast<KArgs>(args)...);
    return cudaGetLastError();
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Async copies global -> shared. 16 bytes a call per thread, both addresses 16-byte aligned. sm_80+: cp.async (L2 only,
// bypassing L1); sm_75 and AMD: an ordinary 16-byte load and store, so tlm_cp_async_wait is then a no-op and the code
// stays correct. Pattern: issue, commit, (compute on an earlier stage), wait<stages - 1>, __syncthreads.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define TLM_HAS_CP_ASYNC 1
#endif
static __device__ __forceinline__ void tlm_cp_async16(void * smem_dst, const void * gmem_src) {
#if defined(TLM_HAS_CP_ASYNC)
    const unsigned s = (unsigned) __cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(s), "l"(gmem_src) : "memory");
#elif defined(TLM_HOST_EMU)
    std::memcpy(smem_dst, gmem_src, 16);
#else
    *(int4 *) smem_dst = *(const int4 *) gmem_src;
#endif
}
static __device__ __forceinline__ void tlm_cp_async_commit() {
#if defined(TLM_HAS_CP_ASYNC)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int N>                                            // wait until at most N committed groups are still in flight
static __device__ __forceinline__ void tlm_cp_async_wait() {
#if defined(TLM_HAS_CP_ASYNC)
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
#endif
}

// sm_90+ (sm_120 among the targets): one thread moves a contiguous run of bytes (multiple of 16, 16-byte aligned) into
// shared memory with the copy engine, completion counted on an mbarrier. Callers check TLM_HAS_BULK and keep a
// tlm_cp_async16 path for the other cards.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define TLM_HAS_BULK 1
static __device__ __forceinline__ void tlm_mbar_init(uint64_t * bar, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(count) : "memory");
}
static __device__ __forceinline__ void tlm_mbar_expect_tx(uint64_t * bar, unsigned bytes) {     // also arrives once
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(bytes) : "memory");
}
static __device__ __forceinline__ bool tlm_mbar_try_wait(uint64_t * bar, unsigned phase) {
    unsigned ok;
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                 : "=r"(ok) : "r"((unsigned) __cvta_generic_to_shared(bar)), "r"(phase) : "memory");
    return ok != 0;
}
static __device__ __forceinline__ void tlm_bulk_g2s(void * smem_dst, const void * gmem_src, unsigned bytes, uint64_t * bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"((unsigned) __cvta_generic_to_shared(smem_dst)), "l"(gmem_src), "r"(bytes),
                    "r"((unsigned) __cvta_generic_to_shared(bar)) : "memory");
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// Tensor cores: one int8 tile product for every target that has one.
//
//   C[16 x 16] (int32) += A[16 x 32] (int8) * B[16 x 32]^T (int8)
//
// A is 16 weight rows x 32 numbers of K, B is 16 columns (tokens) x the same 32 numbers of K: both stored K-contiguous,
// which is how weight rows and activation blocks already are. Loads read from shared memory with a row pitch of `ld`
// bytes (a multiple of 4; 16 for the HIP path). These are warp-collective: all TLM_WS lanes call them together.
// tlm_mma_c_at(c, i, row, col) names the tile position of each accumulator a lane holds (TLM_MMA_C_N of them), for
// epilogues that apply per-row / per-column scales without going through memory.
//
//   NVIDIA sm_80+ : 2 x mma.sync.m16n8k32.s8   (fragment layout as PTX documents for that shape)
//   NVIDIA sm_75  : 8 x mma.sync.m8n8k16.s8    (the same fragments: the m16n8k32 layout is 4 m8n8k16 tiles side by side)
//   AMD gfx11     : 2 x v_wmma_i32_16x16x16_iu8 (wave32; lanes 16-31 repeat the A/B data of lanes 0-15)
//   AMD gfx12     : 2 x v_wmma_i32_16x16x16_iu8 (gfx12 layout: lanes 16-31 hold the second 8 of each 16 K)
//   host emulation: one whole-tile reference, called once per warp
#if defined(TLM_HOST_EMU)
#define TLM_HAS_MMA_I8 1
#define TLM_MMA_C_N 256
struct tlm_mma_a { int8_t v[16][32]; };
struct tlm_mma_b { int8_t v[16][32]; };
struct tlm_mma_c { int32_t v[16 * 16]; };
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#define TLM_HAS_MMA_I8 1
#define TLM_MMA_C_N 8
struct tlm_mma_a { uint32_t r[4]; };
struct tlm_mma_b { uint32_t r[4]; };                        // [n-half 0: k 0-15, k 16-31][n-half 1: ...]
struct tlm_mma_c { int32_t r[8]; };
#elif defined(TLM_HIP) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
                           defined(__gfx1150__) || defined(__gfx1151__))
#define TLM_HAS_MMA_I8 1
#define TLM_MMA_GFX11 1
#define TLM_MMA_C_N 8
typedef int tlm_v4i __attribute__((ext_vector_type(4)));
typedef int tlm_v8i __attribute__((ext_vector_type(8)));
struct tlm_mma_a { tlm_v4i k[2]; };
struct tlm_mma_b { tlm_v4i k[2]; };
struct tlm_mma_c { tlm_v8i r; };
#elif defined(TLM_HIP) && (defined(__gfx1200__) || defined(__gfx1201__))
#define TLM_HAS_MMA_I8 1
#define TLM_MMA_GFX12 1
#define TLM_MMA_C_N 8
typedef int tlm_v2i __attribute__((ext_vector_type(2)));
typedef int tlm_v8i __attribute__((ext_vector_type(8)));
struct tlm_mma_a { tlm_v2i k[2]; };
struct tlm_mma_b { tlm_v2i k[2]; };
struct tlm_mma_c { tlm_v8i r; };
#endif

#if defined(TLM_HAS_MMA_I8)
static __device__ __forceinline__ void tlm_mma_zero(tlm_mma_c & c) {
#if defined(TLM_MMA_GFX11) || defined(TLM_MMA_GFX12)
    c.r = (tlm_v8i) {0, 0, 0, 0, 0, 0, 0, 0};
#elif defined(TLM_HOST_EMU)
    std::memset(c.v, 0, sizeof c.v);
#else
#pragma unroll
    for (int i = 0; i < 8; ++i) c.r[i] = 0;
#endif
}

#if defined(TLM_HOST_EMU)
static inline void tlm_mma_load_a(tlm_mma_a & a, const int8_t * p, int ld) { for (int r = 0; r < 16; ++r) std::memcpy(a.v[r], p + r * ld, 32); }
static inline void tlm_mma_load_b(tlm_mma_b & b, const int8_t * p, int ld) { for (int r = 0; r < 16; ++r) std::memcpy(b.v[r], p + r * ld, 32); }
static inline void tlm_mma(tlm_mma_c & c, const tlm_mma_a & a, const tlm_mma_b & b) {
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 16; ++n) {
            int32_t s = 0;
            for (int k = 0; k < 32; ++k) s += (int32_t) a.v[m][k] * b.v[n][k];
            c.v[m * 16 + n] += s;
        }
}
static inline void tlm_mma_c_at(int i, int & row, int & col) { row = i / 16; col = i % 16; }
#elif defined(__CUDA_ARCH__)
static __device__ __forceinline__ void tlm_mma_load_a(tlm_mma_a & a, const int8_t * p, int ld) {
    const int g = tlm_lane() >> 2, t = tlm_lane() & 3;
    a.r[0] = *(const uint32_t *) (p + g * ld + 4 * t);
    a.r[1] = *(const uint32_t *) (p + (g + 8) * ld + 4 * t);
    a.r[2] = *(const uint32_t *) (p + g * ld + 16 + 4 * t);
    a.r[3] = *(const uint32_t *) (p + (g + 8) * ld + 16 + 4 * t);
}
static __device__ __forceinline__ void tlm_mma_load_b(tlm_mma_b & b, const int8_t * p, int ld) {
    const int g = tlm_lane() >> 2, t = tlm_lane() & 3;
    b.r[0] = *(const uint32_t *) (p + g * ld + 4 * t);
    b.r[1] = *(const uint32_t *) (p + g * ld + 16 + 4 * t);
    b.r[2] = *(const uint32_t *) (p + (g + 8) * ld + 4 * t);
    b.r[3] = *(const uint32_t *) (p + (g + 8) * ld + 16 + 4 * t);
}
static __device__ __forceinline__ void tlm_mma(tlm_mma_c & c, const tlm_mma_a & a, const tlm_mma_b & b) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {                           // n-half j: columns 8j..8j+7
#if __CUDA_ARCH__ >= 800
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+r"(c.r[4 * j + 0]), "+r"(c.r[4 * j + 1]), "+r"(c.r[4 * j + 2]), "+r"(c.r[4 * j + 3])
                     : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[2 * j]), "r"(b.r[2 * j + 1]));
#else
#pragma unroll
        for (int mh = 0; mh < 2; ++mh)                      // rows 8mh..8mh+7
#pragma unroll
            for (int kh = 0; kh < 2; ++kh)                  // k 16kh..16kh+15
                asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                             : "+r"(c.r[4 * j + 2 * mh + 0]), "+r"(c.r[4 * j + 2 * mh + 1])
                             : "r"(a.r[2 * kh + mh]), "r"(b.r[2 * j + kh]));
#endif
    }
}
static __device__ __forceinline__ void tlm_mma_c_at(int i, int & row, int & col) {
    const int g = tlm_lane() >> 2, t = tlm_lane() & 3;
    row = g + 8 * ((i >> 1) & 1);
    col = 8 * (i >> 2) + 2 * t + (i & 1);
}
#elif defined(TLM_MMA_GFX11)
static __device__ __forceinline__ void tlm_mma_load_a(tlm_mma_a & a, const int8_t * p, int ld) {
    const int8_t * q = p + (tlm_lane() & 15) * ld;
    a.k[0] = *(const tlm_v4i *) q;
    a.k[1] = *(const tlm_v4i *) (q + 16);
}
static __device__ __forceinline__ void tlm_mma_load_b(tlm_mma_b & b, const int8_t * p, int ld) {
    const int8_t * q = p + (tlm_lane() & 15) * ld;
    b.k[0] = *(const tlm_v4i *) q;
    b.k[1] = *(const tlm_v4i *) (q + 16);
}
static __device__ __forceinline__ void tlm_mma(tlm_mma_c & c, const tlm_mma_a & a, const tlm_mma_b & b) {
    c.r = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a.k[0], true, b.k[0], c.r, false);
    c.r = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a.k[1], true, b.k[1], c.r, false);
}
static __device__ __forceinline__ void tlm_mma_c_at(int i, int & row, int & col) {
    row = 2 * i + (tlm_lane() >> 4);
    col = tlm_lane() & 15;
}
#elif defined(TLM_MMA_GFX12)
static __device__ __forceinline__ void tlm_mma_load_a(tlm_mma_a & a, const int8_t * p, int ld) {
    const int8_t * q = p + (tlm_lane() & 15) * ld + 8 * (tlm_lane() >> 4);
    a.k[0] = *(const tlm_v2i *) q;
    a.k[1] = *(const tlm_v2i *) (q + 16);
}
static __device__ __forceinline__ void tlm_mma_load_b(tlm_mma_b & b, const int8_t * p, int ld) {
    const int8_t * q = p + (tlm_lane() & 15) * ld + 8 * (tlm_lane() >> 4);
    b.k[0] = *(const tlm_v2i *) q;
    b.k[1] = *(const tlm_v2i *) (q + 16);
}
static __device__ __forceinline__ void tlm_mma(tlm_mma_c & c, const tlm_mma_a & a, const tlm_mma_b & b) {
    c.r = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a.k[0], true, b.k[0], c.r, false);
    c.r = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a.k[1], true, b.k[1], c.r, false);
}
static __device__ __forceinline__ void tlm_mma_c_at(int i, int & row, int & col) {
    row = i + 8 * (tlm_lane() >> 4);
    col = tlm_lane() & 15;
}
#endif

// One half of K alone (H = 0: numbers 0-15, 1: 16-31), for formats whose scale changes every 16
#if !defined(TLM_HOST_EMU)
template <int H>
static __device__ __forceinline__ void tlm_mma_half(tlm_mma_c & c, const tlm_mma_a & a, const tlm_mma_b & b) {
#if defined(TLM_MMA_GFX11)
    c.r = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a.k[H], true, b.k[H], c.r, false);
#elif defined(TLM_MMA_GFX12)
    c.r = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a.k[H], true, b.k[H], c.r, false);
#else
    tlm_mma_a z = a;                                // (NVIDIA's tile takes all 32: the other half zero)
    z.r[H ? 0 : 2] = 0; z.r[H ? 1 : 3] = 0;
    tlm_mma(c, z, b);
#endif
}
#endif

static __device__ __forceinline__ int32_t tlm_mma_c_get(const tlm_mma_c & c, int i) {
#if defined(TLM_HOST_EMU)
    return c.v[i];
#else
    return c.r[i];
#endif
}
// Store the tile row-major (16 x 16 int32, pitch ld elements), e.g. to shared memory for an epilogue
static __device__ __forceinline__ void tlm_mma_store(const tlm_mma_c & c, int32_t * out, int ld) {
    for (int i = 0; i < TLM_MMA_C_N; ++i) {
        int r, cc;
        tlm_mma_c_at(i, r, cc);
        out[r * ld + cc] = tlm_mma_c_get(c, i);
    }
}
#endif // TLM_HAS_MMA_I8


// Tensor cores, f16 (wave 7): one f16 tile product with f32 sums for every target that has one.
//
//   C[16 x 16] (f32) += A[16 x 16] (f16) * B[16 x 16]^T (f16)
//
// A: 16 rows x 16 numbers of K, B: 16 columns x the same 16 of K, both K-contiguous (IEEE half bits) with a row pitch of
// `ld` halves (even; a multiple of 8 for the HIP paths, which load 16-byte vectors). Warp-collective, as the int8 tile.
// tlm_mmh_c_at(i, row, col) names each of the TLM_MMH_C_N accumulators a lane holds.
//
//   NVIDIA sm_80+ : 2 x mma.sync.m16n8k16.f32.f16.f16.f32 (one per 8 columns)
//   NVIDIA sm_75  : 4 x mma.sync.m16n8k8.f32.f16.f16.f32  (the same fragments: k 0-7 then k 8-15)
//   AMD gfx11     : v_wmma_f32_16x16x16_f16 (wave32; lanes 16-31 repeat lanes 0-15's A/B; C rows 2i + lane / 16)
//   AMD gfx12     : v_wmma_f32_16x16x16_f16 (gfx12 layout: lanes 16-31 hold K 8-15; C rows i + 8 (lane / 16))
//   host emulation: the whole tile, sums over k in order in f32 (fma), once per warp
// The sums' order inside a tile is the hardware's: results agree across targets to f32 rounding, not bit for bit.
#if defined(TLM_HOST_EMU)
#define TLM_HAS_MMA_F16 1
#define TLM_MMH_C_N 256
struct tlm_mmh_a { uint16_t v[16][16]; };
struct tlm_mmh_b { uint16_t v[16][16]; };
struct tlm_mmh_c { float v[16 * 16]; };
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
#define TLM_HAS_MMA_F16 1
#define TLM_MMH_C_N 8
struct tlm_mmh_a { uint32_t r[4]; };
struct tlm_mmh_b { uint32_t r[4]; };                        // [n-half j: k 0-7, k 8-15]
struct tlm_mmh_c { float r[8]; };
#elif defined(TLM_MMA_GFX11)
#define TLM_HAS_MMA_F16 1
#define TLM_MMH_C_N 8
typedef _Float16 tlm_v16h __attribute__((ext_vector_type(16)));
typedef _Float16 tlm_v8h __attribute__((ext_vector_type(8)));
typedef float tlm_v8f __attribute__((ext_vector_type(8)));
struct tlm_mmh_a { tlm_v16h k; };
struct tlm_mmh_b { tlm_v16h k; };
struct tlm_mmh_c { tlm_v8f r; };
#elif defined(TLM_MMA_GFX12)
#define TLM_HAS_MMA_F16 1
#define TLM_MMH_C_N 8
typedef _Float16 tlm_v8h __attribute__((ext_vector_type(8)));
typedef float tlm_v8f __attribute__((ext_vector_type(8)));
struct tlm_mmh_a { tlm_v8h k; };
struct tlm_mmh_b { tlm_v8h k; };
struct tlm_mmh_c { tlm_v8f r; };
#endif

#if defined(TLM_HAS_MMA_F16)
#if defined(TLM_HOST_EMU)
static inline void tlm_mmh_zero(tlm_mmh_c & c) { std::memset(c.v, 0, sizeof c.v); }
static inline void tlm_mmh_load_a(tlm_mmh_a & a, const uint16_t * p, int ld) { for (int r = 0; r < 16; ++r) std::memcpy(a.v[r], p + r * ld, 32); }
static inline void tlm_mmh_load_b(tlm_mmh_b & b, const uint16_t * p, int ld) { for (int r = 0; r < 16; ++r) std::memcpy(b.v[r], p + r * ld, 32); }
static inline float tlm_mmh_h2f(uint16_t h) {                // (IEEE half -> float, exact)
    const uint32_t s = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t x;
    if (e == 0) { if (!m) x = s; else { float f = (float) m * 5.9604644775390625e-8f; std::memcpy(&x, &f, 4); x |= s; } }
    else if (e == 31) x = s | 0x7f800000u | (m << 13);
    else x = s | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &x, 4); return f;
}
static inline void tlm_mmh(tlm_mmh_c & c, const tlm_mmh_a & a, const tlm_mmh_b & b) {
    for (int m = 0; m < 16; ++m)
        for (int n = 0; n < 16; ++n) {
            float s = c.v[m * 16 + n];
            for (int k = 0; k < 16; ++k) s = std::fma(tlm_mmh_h2f(a.v[m][k]), tlm_mmh_h2f(b.v[n][k]), s);
            c.v[m * 16 + n] = s;
        }
}
static inline void tlm_mmh_c_at(int i, int & row, int & col) { row = i / 16; col = i % 16; }
static inline float tlm_mmh_c_get(const tlm_mmh_c & c, int i) { return c.v[i]; }
static inline void tlm_mmh_c_set(tlm_mmh_c & c, int i, float v) { c.v[i] = v; }
#elif defined(__CUDA_ARCH__)
static __device__ __forceinline__ void tlm_mmh_zero(tlm_mmh_c & c) {
#pragma unroll
    for (int i = 0; i < 8; ++i) c.r[i] = 0.0f;
}
static __device__ __forceinline__ void tlm_mmh_load_a(tlm_mmh_a & a, const uint16_t * p, int ld) {
    const int g = tlm_lane() >> 2, t = tlm_lane() & 3;
    a.r[0] = *(const uint32_t *) (p + g * ld + 2 * t);
    a.r[1] = *(const uint32_t *) (p + (g + 8) * ld + 2 * t);
    a.r[2] = *(const uint32_t *) (p + g * ld + 8 + 2 * t);
    a.r[3] = *(const uint32_t *) (p + (g + 8) * ld + 8 + 2 * t);
}
static __device__ __forceinline__ void tlm_mmh_load_b(tlm_mmh_b & b, const uint16_t * p, int ld) {
    const int g = tlm_lane() >> 2, t = tlm_lane() & 3;
    b.r[0] = *(const uint32_t *) (p + g * ld + 2 * t);
    b.r[1] = *(const uint32_t *) (p + g * ld + 8 + 2 * t);
    b.r[2] = *(const uint32_t *) (p + (g + 8) * ld + 2 * t);
    b.r[3] = *(const uint32_t *) (p + (g + 8) * ld + 8 + 2 * t);
}
static __device__ __forceinline__ void tlm_mmh(tlm_mmh_c & c, const tlm_mmh_a & a, const tlm_mmh_b & b) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {                           // columns 8j..8j+7
#if __CUDA_ARCH__ >= 800
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                     : "+f"(c.r[4 * j + 0]), "+f"(c.r[4 * j + 1]), "+f"(c.r[4 * j + 2]), "+f"(c.r[4 * j + 3])
                     : "r"(a.r[0]), "r"(a.r[1]), "r"(a.r[2]), "r"(a.r[3]), "r"(b.r[2 * j]), "r"(b.r[2 * j + 1]));
#else
#pragma unroll
        for (int kh = 0; kh < 2; ++kh)                      // k 8kh..8kh+7
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
                         : "+f"(c.r[4 * j + 0]), "+f"(c.r[4 * j + 1]), "+f"(c.r[4 * j + 2]), "+f"(c.r[4 * j + 3])
                         : "r"(a.r[2 * kh]), "r"(a.r[2 * kh + 1]), "r"(b.r[2 * j + kh]));
#endif
    }
}
static __device__ __forceinline__ void tlm_mmh_c_at(int i, int & row, int & col) {
    const int g = tlm_lane() >> 2, t = tlm_lane() & 3;
    row = g + 8 * ((i >> 1) & 1);
    col = 8 * (i >> 2) + 2 * t + (i & 1);
}
static __device__ __forceinline__ float tlm_mmh_c_get(const tlm_mmh_c & c, int i) { return c.r[i]; }
static __device__ __forceinline__ void tlm_mmh_c_set(tlm_mmh_c & c, int i, float v) { c.r[i] = v; }
#elif defined(TLM_MMA_GFX11)
static __device__ __forceinline__ void tlm_mmh_zero(tlm_mmh_c & c) { c.r = (tlm_v8f) {0, 0, 0, 0, 0, 0, 0, 0}; }
static __device__ __forceinline__ void tlm_mmh_load_a(tlm_mmh_a & a, const uint16_t * p, int ld) {
    const uint16_t * q = p + (tlm_lane() & 15) * ld;
    const tlm_v8h lo = *(const tlm_v8h *) q, hi = *(const tlm_v8h *) (q + 8);
    a.k = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
static __device__ __forceinline__ void tlm_mmh_load_b(tlm_mmh_b & b, const uint16_t * p, int ld) {
    const uint16_t * q = p + (tlm_lane() & 15) * ld;
    const tlm_v8h lo = *(const tlm_v8h *) q, hi = *(const tlm_v8h *) (q + 8);
    b.k = __builtin_shufflevector(lo, hi, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
static __device__ __forceinline__ void tlm_mmh(tlm_mmh_c & c, const tlm_mmh_a & a, const tlm_mmh_b & b) {
    c.r = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.k, b.k, c.r);
}
static __device__ __forceinline__ void tlm_mmh_c_at(int i, int & row, int & col) {
    row = 2 * i + (tlm_lane() >> 4);
    col = tlm_lane() & 15;
}
static __device__ __forceinline__ float tlm_mmh_c_get(const tlm_mmh_c & c, int i) { return c.r[i]; }
static __device__ __forceinline__ void tlm_mmh_c_set(tlm_mmh_c & c, int i, float v) { c.r[i] = v; }
#elif defined(TLM_MMA_GFX12)
static __device__ __forceinline__ void tlm_mmh_zero(tlm_mmh_c & c) { c.r = (tlm_v8f) {0, 0, 0, 0, 0, 0, 0, 0}; }
static __device__ __forceinline__ void tlm_mmh_load_a(tlm_mmh_a & a, const uint16_t * p, int ld) {
    a.k = *(const tlm_v8h *) (p + (tlm_lane() & 15) * ld + 8 * (tlm_lane() >> 4));
}
static __device__ __forceinline__ void tlm_mmh_load_b(tlm_mmh_b & b, const uint16_t * p, int ld) {
    b.k = *(const tlm_v8h *) (p + (tlm_lane() & 15) * ld + 8 * (tlm_lane() >> 4));
}
static __device__ __forceinline__ void tlm_mmh(tlm_mmh_c & c, const tlm_mmh_a & a, const tlm_mmh_b & b) {
    c.r = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a.k, b.k, c.r);
}
static __device__ __forceinline__ void tlm_mmh_c_at(int i, int & row, int & col) {
    row = i + 8 * (tlm_lane() >> 4);
    col = tlm_lane() & 15;
}
static __device__ __forceinline__ float tlm_mmh_c_get(const tlm_mmh_c & c, int i) { return c.r[i]; }
static __device__ __forceinline__ void tlm_mmh_c_set(tlm_mmh_c & c, int i, float v) { c.r[i] = v; }
#endif
#endif // TLM_HAS_MMA_F16
