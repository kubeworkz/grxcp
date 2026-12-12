// Argument blocks shared by the wake-word M2 kernels and their host gate.
//
// Until grxcc exists a kernel takes one pointer to a struct the host packs, so
// both sides must agree on the layout exactly. Pointers come first so the
// 32-bit RV32 build and the 64-bit host put the same padding nowhere.
//
// The depthwise and pool kernels take an fp32 COPY of a value whose model
// boundary is fp16. The copy is made by the kernel that writes the boundary
// (bias or pool), so the fp16 rounding still happens exactly once and the next
// kernel does not convert the same neighbour nine times. The values are equal:
// the copy is half_to_float(float_to_half(v)).

#ifndef GRXCP_WAKE_WORD_M2_KERNELS_H
#define GRXCP_WAKE_WORD_M2_KERNELS_H

#include <stdint.h>

struct m2_im2col_args {
  uint64_t in;      // fp16 NHWC
  uint64_t out;     // fp16 K x N, channel/k fastest: out[k + n*K]
  uint32_t frames, c, h, w;
  uint32_t kh, kw, stride, pad, oh, ow;
};

struct m2_dw_args {
  uint64_t in;      // fp32 NHWC copy of the fp16 boundary
  uint64_t weight;  // fp32 ((kh*kw)*C + c), kh/kw fastest
  uint64_t bias;    // fp32 C
  uint64_t out;     // fp16 NHWC
  uint32_t frames, h, w, c;
};

struct m2_bias_args {
  uint64_t in;      // fp32 m x n, column major
  uint64_t bias;    // fp32 m
  uint64_t out;     // fp16 m x n, column major (the model boundary)
  uint64_t out32;   // fp32 m x n, the same values as out
  uint32_t m, n, relu;
};

struct m2_pool_args {
  uint64_t in;      // fp32 NHWC copy of the fp16 boundary
  uint64_t out;     // fp16 NHWC, floor(h/2) x floor(w/2)
  uint64_t out32;   // fp32 NHWC, the same values as out
  uint32_t frames, h, w, c;
};

struct m2_gap_args {
  uint64_t in;      // fp32 NHWC copy of the fp16 boundary
  uint64_t out;     // fp16 C per frame
  uint32_t frames, h, w, c;
};

struct m2_bias32_args {
  uint64_t in;      // fp32 m x n, in place
  uint64_t bias;    // fp32 m
  uint32_t m, n;
};

struct m2_probe_args {
  uint64_t in;      // fp32
  uint64_t out;     // fp32, float -> half -> float
  uint32_t n;
};

#endif  // GRXCP_WAKE_WORD_M2_KERNELS_H
