// Ising local-field and energy kernels.
//
// ising_simt computes F = J * S and E2 in one kernel. ising_energy computes
// E2 from fields that grxblasGemmEx already wrote to F.
//
// One warp evaluates one candidate column. Each lane owns a set of spins, and
// the lanes reduce the doubled energy E2 with a native shuffle. No atomics are
// used.
//
// The 64-bit reduction is split into two 32-bit words so it also works on a
// 32-bit device, where a shuffle cannot move a 64-bit value in one instruction.

#include <grx/device/grx_device.h>
#include <grx/device/grx_warp.h>

#include "common.h"

namespace {

__device__ __forceinline__ int64_t energy_term(int8_t h_i, int8_t spin,
                                               int32_t field) {
  return -(int64_t)spin * (int64_t)field -
         2 * (int64_t)h_i * (int64_t)spin;
}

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
    energy2 += energy_term(h[i], S[f_index], field);
  }

  energy2 = warp_sum_i64(energy2);
  if (lane == 0) E2[col] = energy2;
}

__global__ void ising_energy(ising_energy_args* __UNIFORM__ arg) {
  const int8_t*  h = reinterpret_cast<const int8_t*>(arg->h);
  const int8_t*  S = reinterpret_cast<const int8_t*>(arg->s);
  const int32_t* F = reinterpret_cast<const int32_t*>(arg->f);
  int64_t*       E2 = reinterpret_cast<int64_t*>(arg->e2);

  const uint32_t n = arg->n;
  const uint32_t b = arg->b;
  const uint32_t col = blockIdx.x;
  if (col >= b) return;

  const uint32_t lane = grx::lane_id();
  const uint32_t warp = grx::warp_size();
  int64_t energy2 = 0;

  for (uint32_t i = lane; i < n; i += warp) {
    const uint64_t index = (uint64_t)i + (uint64_t)col * n;
    energy2 += energy_term(h[i], S[index], F[index]);
  }

  energy2 = warp_sum_i64(energy2);
  if (lane == 0) E2[col] = energy2;
}
