#include "router_plan.cuh"
#include "gdn_mid.cuh"
#include "wgemv_epi.cuh"
namespace tlm {
#include "router_xf.inc"
template __global__ void k_router_x<T_BF16>(const RouterArgs);
template __global__ void k_router_xf<T_BF16>(const RouterArgs);
}
