// Argument blocks shared by the Ising kernels and their host gate.
//
// All matrices are column-major. J is N x N, h is N, S is N x B, F is N x B,
// and E2 is B. The host and the kernels must agree on these layouts exactly.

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

struct ising_energy_args {
  uint64_t h;    // int8_t[N]
  uint64_t s;    // int8_t[N * B], column-major
  uint64_t f;    // int32_t[N * B], column-major
  uint64_t e2;   // int64_t[B]
  uint32_t n;
  uint32_t b;
};

#endif  // GRXCP_ISING_COMMON_H
