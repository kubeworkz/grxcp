// Argument blocks for the transformer-block fusion prototype kernels. Shared by
// the device kernels and the host gate, so both sides see the same layout.
// The batched bias is no longer here: it is a grxDNN shared-image kernel with
// its ABI in src/libs/grxdnn/dnn_abi.h.

#ifndef GRXCP_BLOCK_FUSION_ABI_H
#define GRXCP_BLOCK_FUSION_ABI_H

#include <stdint.h>

#define BLOCK_FUSION_ABI_VERSION 1u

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
