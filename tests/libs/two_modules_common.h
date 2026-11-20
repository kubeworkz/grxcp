// Argument block shared by the two-module kernel and its host test.
//
// One header rather than two declarations that look alike: until grxcc exists a
// kernel takes a pointer to a struct the host packs, so both sides must agree on
// the layout exactly.

#ifndef GRXCP_TWO_MODULES_COMMON_H
#define GRXCP_TWO_MODULES_COMMON_H

#include <stdint.h>

struct two_modules_args {
  uint32_t n;
  uint64_t in;
  uint64_t out;
};

#endif
