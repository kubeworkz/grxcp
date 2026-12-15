// Device kernels for the transformer-block fusion prototype.
//
// These are prototype kernels, not part of grxDNN's shipping image. They reuse
// grxDNN's device arithmetic helpers so the fused results match the unfused
// block bit for bit: the GELU helpers and softmax exponential below are the
// same operations in the same order as kernels/elementwise.cpp and
// kernels/norm.cpp.
//
// Built with ci/build_kernel.sh --slot 1 so the module sits beside the shared
// grxBLAS/grxDNN image at slot 0.

#include <grx/device/grx_cg.h>
#include <grx/device/grx_cycles.h>

#include "block_fusion_abi.h"
#include "../../src/libs/grxdnn/kernels/dnn_device.h"

namespace {

namespace cg = grx::cg;

using grxdnn_dev::dev_copysign;
using grxdnn_dev::dev_exp;
using grxdnn_dev::dev_exp_nonpos;
using grxdnn_dev::dev_fabs;
using grxdnn_dev::dev_fmax;
using grxdnn_dev::dev_fmin;
using grxdnn_dev::kNegInf;
using grxdnn_dev::RowMap;
using grxdnn_dev::row_map;

__forceinline__ float dev_tanh(float x) {
  const float ax = dev_fabs(x);
  const float e = dev_exp(2.0f * ax);
  const float t = 1.0f - 2.0f / (e + 1.0f);
  return dev_copysign(t, x);
}

__forceinline__ float dev_erf(float x) {
  const float ax0 = dev_fabs(x);
  const float ax = dev_fmin(ax0, 4.0f);

  const float p  = 0.3275911f;
  const float a1 = 0.254829592f;
  const float a2 = -0.284496736f;
  const float a3 = 1.421413741f;
  const float a4 = -1.453152027f;
  const float a5 = 1.061405429f;

  const float t = 1.0f / (1.0f + p * ax);
  const float poly = t * (a1 + t * (a2 + t * (a3 + t * (a4 + t * a5))));
  const float y = 1.0f - poly * dev_exp(-ax * ax);
  return dev_copysign(y, x);
}

__forceinline__ float dev_gelu_exact(float x) {
  const float kInvSqrt2 = 0.70710678118654752440f;
  return 0.5f * x * (1.0f + dev_erf(x * kInvSqrt2));
}

__forceinline__ float dev_gelu_tanh(float x) {
  const float kSqrt2OverPi = 0.79788456080286535588f;
  const float kCoef = 0.044715f;
  const float inner = kSqrt2OverPi * (x + kCoef * x * x * x);
  return 0.5f * x * (1.0f + dev_tanh(inner));
}

}  // namespace

__global__ void fusion_add_bias_batched(
    fusion_bias_batched_args* __UNIFORM__ arg) {
  if (arg->abi_version != BLOCK_FUSION_ABI_VERSION) return;
  grx::cycle_probe probe(reinterpret_cast<grxCycleSlot*>(arg->cycles));

  const uint32_t b = blockIdx.y;
  const float* x = reinterpret_cast<const float*>(arg->x) +
                   (size_t)b * (size_t)arg->batch_stride_x;
  const float* bias = reinterpret_cast<const float*>(arg->bias) +
                      (size_t)b * (size_t)arg->batch_stride_bias;
  float* y = reinterpret_cast<float*>(arg->y) +
             (size_t)b * (size_t)arg->batch_stride_y;

  const uint32_t rows = arg->rows, cols = arg->cols;
  const int32_t ldx = arg->ldx, ldy = arg->ldy;

  const RowMap m = row_map();
  for (uint32_t r = m.row; r < rows; r += m.stride) {
    const float* xr = x + (size_t)r * (size_t)ldx;
    float* yr = y + (size_t)r * (size_t)ldy;
    for (uint32_t j = m.lane; j < cols; j += m.width)
      yr[j] = xr[j] + bias[j];
  }
}

__global__ void fusion_gelu_bias(fusion_gelu_bias_args* __UNIFORM__ arg) {
  if (arg->abi_version != BLOCK_FUSION_ABI_VERSION) return;
  grx::cycle_probe probe(reinterpret_cast<grxCycleSlot*>(arg->cycles));

  const float* x = reinterpret_cast<const float*>(arg->x);
  const float* bias = reinterpret_cast<const float*>(arg->bias);
  float* y = reinterpret_cast<float*>(arg->y);
  const uint32_t rows = arg->rows, cols = arg->cols;
  const int32_t ldx = arg->ldx, ldy = arg->ldy;
  const uint32_t tanh_mode = arg->mode;

  const RowMap m = row_map();
  for (uint32_t r = m.row; r < rows; r += m.stride) {
    const float* xr = x + (size_t)r * (size_t)ldx;
    float* yr = y + (size_t)r * (size_t)ldy;
    if (tanh_mode) {
      for (uint32_t j = m.lane; j < cols; j += m.width) {
        const float v = xr[j] + bias[j];
        yr[j] = dev_gelu_tanh(v);
      }
    } else {
      for (uint32_t j = m.lane; j < cols; j += m.width) {
        const float v = xr[j] + bias[j];
        yr[j] = dev_gelu_exact(v);
      }
    }
  }
}

__global__ void fusion_causal_softmax(
    fusion_causal_softmax_args* __UNIFORM__ arg) {
  if (arg->abi_version != BLOCK_FUSION_ABI_VERSION) return;
  grx::cycle_probe probe(reinterpret_cast<grxCycleSlot*>(arg->cycles));

  float* scores = reinterpret_cast<float*>(arg->scores);
  const uint32_t rows = arg->rows, cols = arg->cols;
  const int32_t ld = arg->ld;

  const RowMap m = row_map();
  auto tile = cg::tiled_partition<VX_CFG_NUM_THREADS>(cg::this_thread_block());

  for (uint32_t r = m.row; r < rows; r += m.stride) {
    const uint32_t query = r % cols;
    float* row = scores + (size_t)r * (size_t)ld;

    float part = kNegInf;
    for (uint32_t j = m.lane; j <= query; j += m.width)
      part = dev_fmax(part, row[j]);
    const float row_max = tile.reduce(part, cg::greater<float>());

    float sum = 0.0f;
    for (uint32_t j = m.lane; j <= query; j += m.width) {
      const float e = dev_exp_nonpos(row[j] - row_max);
      row[j] = e;
      sum += e;
    }
    // Future keys contribute zero, and adding zero does not change the sum.
    for (uint32_t j = query + 1u + m.lane; j < cols; j += m.width)
      row[j] = 0.0f;
    const float row_sum = tile.reduce(sum, cg::plus<float>());

    const float inv = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
    for (uint32_t j = m.lane; j < cols; j += m.width)
      row[j] *= inv;
  }
}
