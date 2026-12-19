// tierlm engine: the few GPU runtime names it uses, for NVIDIA (CUDA) and AMD (ROCm/HIP) from one source.
// No other library: build with nvcc (TLM_CUDA) or hipcc / clang -x hip (TLM_HIP).
#pragma once

#if defined(TLM_HOST_EMU)
// (tests on a machine without a GPU: the dot products' bit work run as plain C++)
#include <cstdint>
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __constant__
#define __align__(n) alignas(n)
struct int4 { int x, y, z, w; };
typedef uint16_t __half;
typedef uint16_t tlm_bf16;
#elif defined(TLM_HIP) || defined(__HIP_PLATFORM_AMD__)
#ifndef TLM_HIP
#define TLM_HIP 1
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#define cudaError_t                 hipError_t
#define cudaSuccess                 hipSuccess
#define cudaStream_t                hipStream_t
#define cudaEvent_t                 hipEvent_t
#define cudaGraph_t                 hipGraph_t
#define cudaGraphExec_t             hipGraphExec_t
#define cudaMalloc                  hipMalloc
#define cudaMallocHost              hipHostMalloc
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
#define cudaEventDestroy            hipEventDestroy
#define cudaGraphInstantiate        hipGraphInstantiate
#define cudaGraphLaunch             hipGraphLaunch
#define cudaGraphDestroy            hipGraphDestroy
#define cudaGraphExecDestroy        hipGraphExecDestroy
#define cudaGetLastError            hipGetLastError
#define cudaGetErrorString          hipGetErrorString
#define cudaSetDevice               hipSetDevice
#define cudaGetDeviceCount          hipGetDeviceCount
#define cudaMemGetInfo              hipMemGetInfo
#define cudaDeviceGetAttribute      hipDeviceGetAttribute
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDeviceSynchronize       hipDeviceSynchronize
typedef __hip_bfloat16 tlm_bf16;
#else
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
typedef __nv_bfloat16 tlm_bf16;
#endif

#ifndef TLM_WS
#define TLM_WS 32                // lanes a warp: NVIDIA, and AMD RDNA (gfx11/gfx12) built for wave32
#endif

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
