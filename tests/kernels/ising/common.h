// Argument block shared by the SIMT Ising kernel and its host gate.
//
// All matrices are column-major. J is N x N, h is N, S is N x B, F is N x B,
// and E2 is B. The host and the kernel must agree on this layout exactly.

#ifndef GRXCP_ISING_COMMON_H
#define GRXCP_ISING_COMMON_H

#include <stdint.h>

struct ising_args {
  uint64_t j;    // int8_t[N * N], column-major
  uint64_t h;    // int8_t[N]
  uint64_t s;    // int8_t[N * B], column-major
  uint64_t f;    // int32_t[N * B], column-major
  uint64_t e2;   // int64_t[B]
  uint32_t n;
  uint32_t b;
};

#endif  // GRXCP_ISING_COMMON_H
