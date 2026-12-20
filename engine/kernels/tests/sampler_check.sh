#!/bin/sh
# The device sampler's checks (engine/kernels/sampler.cuh), standalone, one translation unit at a time:
#
#   sampler_check.sh emu [cases]   host emulation against src/sampler.* (tests/sampler_emu.cpp; default 4000 cases)
#   sampler_check.sh expf          smp_expf against this machine's expf, every float in [-104, 0]
#   sampler_check.sh cuda          clang CUDA -> PTX -> CUDA 12.8 ptxas for sm_75, sm_86, sm_89, sm_120 (sm_120 from
#                                  sm_90 PTX: clang 18 has no sm_120); CUDA128 = a CUDA 12.8 tree, CLANG_STUB = a folder
#                                  with an empty curand_mtgp32_kernel.h (as engine/kernels/Makefile's check-cuda)
#   sampler_check.sh hip           clang -x hip with tests/hip_shim.h for gfx1100, gfx1101, gfx1102, gfx1200, gfx1201
#   sampler_check.sh gpu [cases]   the emulation's cases on a real card (nvcc; NVCC_FLAGS for extra flags)
#   sampler_check.sh all           emu, expf, cuda, hip
set -e
here=$(cd "$(dirname "$0")" && pwd)
k=$(cd "$here/.." && pwd)
root=$(cd "$k/../.." && pwd)
B=${B:-$k/build}
CXX=${CXX:-g++}
CLANG=${CLANG:-clang++}
NVCC=${NVCC:-nvcc}
CUDA128=${CUDA128:-/usr/local/cuda-12.8}
CLANG_STUB=${CLANG_STUB:-$B/stub}
mkdir -p "$B"
inc="-I$root/src -I$root/engine/include -I$root/engine"
what=${1:-all}
case $what in
emu|all)
    $CXX -O2 -std=c++17 -ffp-contract=off -Wall -Wextra -Wno-unknown-pragmas $inc "$here/sampler_emu.cpp" "$root/src/sampler.cpp" -o "$B/sampler_emu"
    "$B/sampler_emu" ${2:-4000} ;;
esac
case $what in
expf|all)
    $CXX -O2 -std=c++17 -ffp-contract=off "$here/sampler_expf.cpp" -o "$B/sampler_expf"
    "$B/sampler_expf" ;;
esac
case $what in
cuda|all)
    mkdir -p "$CLANG_STUB" && touch "$CLANG_STUB/curand_mtgp32_kernel.h"
    for p in "sm_75 sm_75" "sm_86 sm_86" "sm_89 sm_89" "sm_90 sm_120"; do set -- $p
        $CLANG -x cuda --cuda-path="$CUDA128" --cuda-device-only --cuda-gpu-arch=$1 -isystem "$CLANG_STUB" -DTLM_NO_LAUNCH \
            -std=c++17 -O2 -Wno-unknown-cuda-version -S "$here/sampler_compile.cu" -o "$B/smp_$1.ptx"
        "$CUDA128/bin/ptxas" -arch=$2 -O3 "$B/smp_$1.ptx" -o "$B/smp_$2.cubin"
        echo "sampler cuda: $2 ok (fp32 fma in PTX: $(grep -c 'fma.rn.f32' "$B/smp_$1.ptx"), want 0)"
    done ;;
esac
case $what in
hip|all)
    for a in gfx1100 gfx1101 gfx1102 gfx1200 gfx1201; do
        $CLANG -x hip --cuda-device-only -nogpuinc -nogpulib --offload-arch=$a -DTLM_HIP -DTLM_HIP_SHIM -I"$root/engine" \
            -std=c++17 -O2 -S "$here/sampler_compile.cu" -o "$B/smp_$a.s"
        echo "sampler hip: $a ok"
    done ;;
esac
case $what in
gpu)
    $NVCC -std=c++17 -O3 $inc "$here/sampler_gpu.cu" "$root/src/sampler.cpp" -o "$B/sampler_gpu" $NVCC_FLAGS \
        -gencode arch=compute_75,code=sm_75 -gencode arch=compute_86,code=sm_86 \
        -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120
    "$B/sampler_gpu" ${2:-1000} ;;
esac
