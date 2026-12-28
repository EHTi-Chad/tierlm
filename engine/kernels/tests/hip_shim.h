// Compile checks of the HIP device code without ROCm installed: the few HIP names the kernel library uses, spelled with
// clang's own AMDGPU builtins. Used only with -DTLM_HIP -DTLM_HIP_SHIM and
//     clang++ -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=gfx1100 (gfx1101, gfx1102, gfx1200, gfx1201)
// It is a compile check, not a runtime: real builds use hipcc and <hip/hip_runtime.h>.
#pragma once
#include <cstddef>
#include <cstdint>

#define __host__ __attribute__((host))
#define __device__ __attribute__((device))
#define __global__ __attribute__((global))
#define __shared__ __attribute__((shared))
#define __constant__ __attribute__((constant))
#define __forceinline__ __inline__ __attribute__((always_inline))
#define __align__(n) __attribute__((aligned(n)))
#define __launch_bounds__(n) __attribute__((amdgpu_flat_work_group_size(1, n)))

struct __tlm_u3 { unsigned x, y, z; };
#define threadIdx (__tlm_u3{__builtin_amdgcn_workitem_id_x(), __builtin_amdgcn_workitem_id_y(), __builtin_amdgcn_workitem_id_z()})
#define blockIdx (__tlm_u3{__builtin_amdgcn_workgroup_id_x(), __builtin_amdgcn_workgroup_id_y(), __builtin_amdgcn_workgroup_id_z()})
#define blockDim (__tlm_u3{(unsigned) __builtin_amdgcn_workgroup_size_x(), (unsigned) __builtin_amdgcn_workgroup_size_y(), (unsigned) __builtin_amdgcn_workgroup_size_z()})
#define gridDim (__tlm_u3{__builtin_amdgcn_grid_size_x() / (unsigned) __builtin_amdgcn_workgroup_size_x(), 1u, 1u})

struct __attribute__((aligned(16))) int4 { int x, y, z, w; };
struct __attribute__((aligned(8))) uint2 { unsigned x, y; };
typedef _Float16 __half;
struct __hip_bfloat16 { unsigned short data; };
typedef int hipError_t;
typedef void * hipStream_t;

static __device__ __forceinline__ float __half2float(__half h) { return (float) h; }
static __device__ __forceinline__ void __syncthreads() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
}
static __device__ __forceinline__ int __tlm_lane_id() { return (int) __builtin_amdgcn_mbcnt_lo(~0u, 0u); }   // wave32
static __device__ __forceinline__ int __tlm_bperm(int src_lane, int v) { return __builtin_amdgcn_ds_bpermute(src_lane << 2, v); }
static __device__ __forceinline__ int __shfl_xor(int v, int m, int w) {
    const int l = __tlm_lane_id();
    return __tlm_bperm((l & ~(w - 1)) | ((l ^ m) & (w - 1)), v);
}
static __device__ __forceinline__ float __shfl_xor(float v, int m, int w) { return __builtin_bit_cast(float, __shfl_xor(__builtin_bit_cast(int, v), m, w)); }
static __device__ __forceinline__ int __shfl(int v, int s, int w) { const int l = __tlm_lane_id(); return __tlm_bperm((l & ~(w - 1)) + s, v); }
static __device__ __forceinline__ float __shfl(float v, int s, int w) { return __builtin_bit_cast(float, __shfl(__builtin_bit_cast(int, v), s, w)); }
static __device__ __forceinline__ unsigned long long __ballot(int p) { return __builtin_amdgcn_ballot_w32(p != 0); }

// device versions of the C library calls the headers make (HIP's headers provide these)
extern "C" {
__device__ inline void * memcpy(void * d, const void * s, size_t n) { return __builtin_memcpy(d, s, n); }
__device__ inline float fmaxf(float a, float b) { return __builtin_fmaxf(a, b); }
__device__ inline float fabsf(float a) { return __builtin_fabsf(a); }
__device__ inline float roundf(float a) { return __builtin_roundf(a); }
__device__ inline float fmaf(float a, float b, float c) { return __builtin_fmaf(a, b, c); }
__device__ inline double fma(double a, double b, double c) { return __builtin_fma(a, b, c); }
__device__ inline float ldexpf(float a, int e) { return __builtin_ldexpf(a, e); }
// (the window kernels' maths: compile-check stand-ins built from LLVM's AMDGPU intrinsics; ROCm's own are exact)
__device__ inline float expf(float a) { return __builtin_expf(a); }
__device__ inline float sqrtf(float a) { return __builtin_sqrtf(a); }
__device__ inline float log1pf(float a) { return __builtin_logf(1.0f + a); }
__device__ inline float sinf(float a) { return __builtin_amdgcn_sinf(a * 0.15915494f); }
__device__ inline float cosf(float a) { return __builtin_amdgcn_cosf(a * 0.15915494f); }
__device__ inline float powf(float a, float b) { return __builtin_exp2f(b * __builtin_log2f(a)); }
}
#define INFINITY __builtin_inff()
static __device__ __forceinline__ int atomicAdd(int * p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static __device__ __forceinline__ unsigned atomicAdd(unsigned * p, unsigned v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
static __device__ __forceinline__ void __threadfence() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent"); }
