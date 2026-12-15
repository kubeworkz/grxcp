// Argument blocks for the transformer-block fusion prototype kernels. Shared by
// the device kernels and the host gate, so both sides see the same layout.

#ifndef GRXCP_BLOCK_FUSION_ABI_H
#define GRXCP_BLOCK_FUSION_ABI_H

#include <stdint.h>

#define BLOCK_FUSION_ABI_VERSION 1u

// Batched bias add. Batch member b applies bias[b * batch_stride_bias] to the
// rows starting at x[b * batch_stride_x] and writes them at y[b * y_stride].
struct fusion_bias_batched_args {
  uint32_t abi_version;
  uint32_t rows;
  uint32_t cols;
  uint32_t batch;
  int32_t  ldx;
  int32_t  ldy;
  uint64_t x;
  uint64_t bias;
  uint64_t y;
  int64_t  batch_stride_x;
  int64_t  batch_stride_bias;
  int64_t  batch_stride_y;
  uint64_t cycles;
};

// y = gelu(x + bias), with the same GELU form as grxdnnGeluForward.
struct fusion_gelu_bias_args {
  uint32_t abi_version;
  uint32_t rows;
  uint32_t cols;
  int32_t  ldx;
  int32_t  ldy;
  uint32_t mode;
  uint64_t x;
  uint64_t bias;
  uint64_t y;
  uint64_t cycles;
};

// In-place causal mask plus row softmax over `rows` rows of `cols` columns.
struct fusion_causal_softmax_args {
  uint32_t abi_version;
  uint32_t rows;
  uint32_t cols;
  int32_t  ld;
  uint64_t scores;
  uint64_t cycles;
};

#endif  // GRXCP_BLOCK_FUSION_ABI_H
