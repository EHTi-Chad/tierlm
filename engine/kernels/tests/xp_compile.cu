// Compile check of the pipelined experts (wexp_pipe.cuh) alone: PTX and SASS for sm_90 / sm_120, and sm_120a with the native E2M1
// conversion (TLM_XP_FORCE_CVT under clang 18, which has no sm_120a; nvcc says it itself). See ../Makefile (check-xp).
#include "../wexp_pipe.cuh"
