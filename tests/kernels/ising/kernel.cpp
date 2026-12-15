// SIMT Ising local-field and energy kernel.
//
// One warp evaluates one candidate column. Each lane owns a set of spins,
// computes F = J * S for them, and writes F to global memory. The lanes then
// reduce the doubled energy E2 with a native shuffle. No atomics are used.
//
// The 64-bit reduction is split into two 32-bit words so it also works on a
// 32-bit device, where a shuffle cannot move a 64-bit value in one instruction.

#include <grx/device/grx_device.h>
#include <grx/device/grx_warp.h>

#include "common.h"

namespace {

__device__ __forceinline__ int64_t warp_sum_i64(int64_t value) {
  uint32_t lo = (uint32_t)(uint64_t)value;
  uint32_t hi = (uint32_t)((uint64_t)value >> 32);

  for (uint32_t delta = grx::warp_size() / 2; delta > 0; delta >>= 1) {
    const uint32_t other_lo = __shfl_down_sync(GRX_FULL_MASK, lo, delta);
    const uint32_t other_hi = __shfl_down_sync(GRX_FULL_MASK, hi, delta);
    const uint32_t sum_lo = lo + other_lo;
    const uint32_t carry = (sum_lo < lo) ? 1u : 0u;
    hi = hi + other_hi + carry;
    lo = sum_lo;
  }

  return (int64_t)(((uint64_t)hi << 32) | (uint64_t)lo);
}

}  // namespace

__global__ void ising_simt(ising_args* __UNIFORM__ arg) {
  const int8_t*  J = reinterpret_cast<const int8_t*>(arg->j);
  const int8_t*  h = reinterpret_cast<const int8_t*>(arg->h);
  const int8_t*  S = reinterpret_cast<const int8_t*>(arg->s);
  int32_t*       F = reinterpret_cast<int32_t*>(arg->f);
  int64_t*       E2 = reinterpret_cast<int64_t*>(arg->e2);

  const uint32_t n = arg->n;
  const uint32_t b = arg->b;
  const uint32_t col = blockIdx.x;
  if (col >= b) return;

  const uint32_t lane = grx::lane_id();
  const uint32_t warp = grx::warp_size();
  int64_t energy2 = 0;

  for (uint32_t i = lane; i < n; i += warp) {
    int32_t field = 0;
    for (uint32_t j = 0; j < n; ++j) {
      const uint64_t j_index = (uint64_t)i + (uint64_t)j * n;
      const uint64_t s_index = (uint64_t)j + (uint64_t)col * n;
      field += (int32_t)J[j_index] * (int32_t)S[s_index];
    }

    const uint64_t f_index = (uint64_t)i + (uint64_t)col * n;
    F[f_index] = field;

    const int32_t spin = (int32_t)S[f_index];
    energy2 -= (int64_t)spin * (int64_t)field;
    energy2 -= 2 * (int64_t)h[i] * (int64_t)spin;
  }

  energy2 = warp_sum_i64(energy2);
  if (lane == 0) E2[col] = energy2;
}
