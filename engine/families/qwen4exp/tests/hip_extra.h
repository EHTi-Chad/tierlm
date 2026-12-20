// The device names the qwen4exp kernels use beyond engine/kernels/tests/hip_shim.h (which line m owns), for the
// compile check only (clang -x hip -nogpuinc): HIP's real headers have all of these.
#pragma once
#include "kernels/tests/hip_shim.h"
struct __attribute__((aligned(16))) float4 { float x, y, z, w; };
#define INFINITY __builtin_inff()
extern "C" {
__device__ inline float expf(float a) { return __builtin_expf(a); }
__device__ inline float log1pf(float a) { return __builtin_log1pf(a); }
__device__ inline float sqrtf(float a) { return __builtin_sqrtf(a); }
__device__ inline float rsqrtf(float a) { return 1.0f / __builtin_sqrtf(a); }
__device__ inline float powf(float a, float b) { return __builtin_powf(a, b); }
__device__ inline float cosf(float a) { return __builtin_cosf(a); }
__device__ inline float sinf(float a) { return __builtin_sinf(a); }
__device__ inline float copysignf(float a, float b) { return __builtin_copysignf(a, b); }
__device__ inline void * memset(void * d, int v, size_t n) { return __builtin_memset(d, v, n); }
}
static __device__ __forceinline__ int min(int a, int b) { return a < b ? a : b; }
static __device__ __forceinline__ int max(int a, int b) { return a > b ? a : b; }
static __device__ __forceinline__ unsigned __float_as_uint(float f) { return __builtin_bit_cast(unsigned, f); }
static __device__ __forceinline__ __half __float2half(float f) { return (__half) f; }
static __device__ __forceinline__ void __threadfence() { __builtin_amdgcn_fence(__ATOMIC_SEQ_CST, "agent"); }
static __device__ __forceinline__ int atomicAdd(int * p, int v) { return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT); }
static __device__ __forceinline__ unsigned atomicAdd(unsigned * p, unsigned v) { return __hip_atomic_fetch_add(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP); }
