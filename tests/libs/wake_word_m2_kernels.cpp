// Wake-word M2 device kernels: im2col, depthwise, bias+ReLU, max pool, global
// average and the fp16 conversion helpers.
//
// Built by ci/build_kernel.sh with the configuration recorded in the installed
// sysroot. The depthwise kernel is the kit's own: it reads an fp32 copy of the
// fp16 boundary, adds the fp32 bias, computes in fp32 and stores fp16, because
// the SIMT core's fp16 arithmetic is not established.
//
// The conversion is kit-owned for the same reason: grx::wmma::half is storage,
// not arithmetic. tests/libs/test_wake_word_m2.cpp mirrors these two functions
// and gates them on a probe kernel, so a device that rounds differently says so
// rather than quietly shifting every layer.
//
// EVERY KERNEL IS A GRID-STRIDE LOOP. The natural shape is one thread per
// element, which on the 120-frame split is 960,000 threads and 15,000 CTAs for
// a single bias pass. simx charges per CTA far more than for the work, so the
// host caps the grid (see launch() in the gate) and the loop walks the rest.
// The arithmetic and the index order are unchanged.

#include <grx/device/grx_device.h>

#include "wake_word_m2_kernels.h"

namespace {

__device__ inline float m2_half_to_float(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1fu;
  uint32_t mant = h & 0x3ffu;
  uint32_t x;
  if (exp == 0) {
    if (mant == 0) {
      x = sign;
    } else {
      int shift = 0;
      while (!(mant & 0x400u)) { mant <<= 1; ++shift; }
      mant &= 0x3ffu;
      x = sign | ((uint32_t)(127 - 15 - shift) << 23) | (mant << 13);
    }
  } else if (exp == 0x1f) {
    x = sign | 0x7f800000u | (mant << 13);
  } else {
    x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  union { uint32_t u; float f; } v;
  v.u = x;
  return v.f;
}

__device__ inline uint16_t m2_float_to_half(float f) {
  union { uint32_t u; float f; } v;
  v.f = f;
  const uint32_t x = v.u;
  const uint32_t sign = (x >> 16) & 0x8000u;
  const uint32_t biased = (x >> 23) & 0xffu;
  const uint32_t mant = x & 0x7fffffu;
  if (biased == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0u));
  const int32_t exp = (int32_t)biased - 127 + 15;
  if (exp >= 0x1f) return (uint16_t)(sign | 0x7c00u);
  if (exp <= 0) return (uint16_t)sign;
  uint32_t h = sign | ((uint32_t)exp << 10) | (mant >> 13);
  const uint32_t rem = mant & 0x1fffu;
  if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
  return (uint16_t)h;
}

__device__ inline uint32_t m2_index() {
  return blockIdx.x * blockDim.x + threadIdx.x;
}

__device__ inline uint32_t m2_stride() {
  return blockDim.x * gridDim.x;
}

}  // namespace

__global__ void m2_im2col(m2_im2col_args* __UNIFORM__ a) {
  const uint32_t ohw = a->oh * a->ow;
  const uint32_t kdim = a->kh * a->kw * a->c;
  const uint32_t total = a->frames * ohw * kdim;
  const uint16_t* in = reinterpret_cast<const uint16_t*>((uintptr_t)a->in);
  uint16_t* out = reinterpret_cast<uint16_t*>((uintptr_t)a->out);

  for (uint32_t i = m2_index(); i < total; i += m2_stride()) {
    const uint32_t k = i % kdim;
    const uint32_t p = i / kdim;          // frame-major position
    const uint32_t f = p / ohw;
    const uint32_t pos = p % ohw;
    const uint32_t oy = pos / a->ow;
    const uint32_t ox = pos % a->ow;
    const uint32_t ci = k % a->c;
    const uint32_t kk = k / a->c;
    const uint32_t kx = kk % a->kw;
    const uint32_t ky = kk / a->kw;
    const int32_t iy = (int32_t)(oy * a->stride) - (int32_t)a->pad + (int32_t)ky;
    const int32_t ix = (int32_t)(ox * a->stride) - (int32_t)a->pad + (int32_t)kx;

    uint16_t v = 0;
    if (iy >= 0 && iy < (int32_t)a->h && ix >= 0 && ix < (int32_t)a->w) {
      const uint32_t at = ((f * a->h + (uint32_t)iy) * a->w + (uint32_t)ix) * a->c + ci;
      v = in[at];
    }
    out[i] = v;
  }
}

__global__ void m2_dw(m2_dw_args* __UNIFORM__ a) {
  const uint32_t total = a->frames * a->h * a->w * a->c;
  const float* in = reinterpret_cast<const float*>((uintptr_t)a->in);
  const float* w = reinterpret_cast<const float*>((uintptr_t)a->weight);
  const float* bias = reinterpret_cast<const float*>((uintptr_t)a->bias);
  uint16_t* out = reinterpret_cast<uint16_t*>((uintptr_t)a->out);

  for (uint32_t i = m2_index(); i < total; i += m2_stride()) {
    const uint32_t ch = i & 63;
    const uint32_t p = i >> 6;
    uint32_t x, y, f;
    if (a->w == 5 && a->h == 25) {
      x = p % 5; y = (p / 5) % 25; f = p / 125;
    } else if (a->w == 2 && a->h == 12) {
      x = p & 1; y = (p >> 1) % 12; f = p / 24;
    } else if (a->w == 1 && a->h == 6) {
      x = 0; y = p % 6; f = p / 6;
    } else {
      x = p % a->w; y = (p / a->w) % a->h; f = p / (a->h * a->w);
    }

    float sum = bias[ch];
    for (uint32_t ky = 0; ky < 3; ++ky) {
      const int32_t iy = (int32_t)y - 1 + (int32_t)ky;
      if (iy < 0 || iy >= (int32_t)a->h) continue;
      for (uint32_t kx = 0; kx < 3; ++kx) {
        const int32_t ix = (int32_t)x - 1 + (int32_t)kx;
        if (ix < 0 || ix >= (int32_t)a->w) continue;
        const uint32_t at = ((f * a->h + (uint32_t)iy) * a->w + (uint32_t)ix) * a->c + ch;
        sum += in[at] * w[(ky * 3 + kx) * a->c + ch];
      }
    }
    out[i] = m2_float_to_half(sum > 0.0f ? sum : 0.0f);
  }
}

__global__ void m2_bias(m2_bias_args* __UNIFORM__ a) {
  const uint32_t total = a->m * a->n;
  const float* in = reinterpret_cast<const float*>((uintptr_t)a->in);
  const float* bias = reinterpret_cast<const float*>((uintptr_t)a->bias);
  uint16_t* out = reinterpret_cast<uint16_t*>((uintptr_t)a->out);
  float* out32 = reinterpret_cast<float*>((uintptr_t)a->out32);
  for (uint32_t i = m2_index(); i < total; i += m2_stride()) {
    const uint32_t ch = (a->m == 64) ? (i & 63) : (i % a->m);
    float v = in[i] + bias[ch];
    if (a->relu && v < 0.0f) v = 0.0f;
    const uint16_t h = m2_float_to_half(v);
    out[i] = h;
    out32[i] = m2_half_to_float(h);
  }
}

__global__ void m2_pool(m2_pool_args* __UNIFORM__ a) {
  const uint32_t oh = a->h / 2, ow = a->w / 2;
  const uint32_t total = a->frames * oh * ow * a->c;
  const float* in = reinterpret_cast<const float*>((uintptr_t)a->in);
  uint16_t* out = reinterpret_cast<uint16_t*>((uintptr_t)a->out);
  float* out32 = reinterpret_cast<float*>((uintptr_t)a->out32);
  for (uint32_t i = m2_index(); i < total; i += m2_stride()) {
    const uint32_t ch = i & 63;
    const uint32_t p = i >> 6;
    uint32_t ox, oy, f;
    if (ow == 2 && oh == 12) {
      ox = p & 1; oy = (p >> 1) % 12; f = p / 24;
    } else if (ow == 1 && oh == 6) {
      ox = 0; oy = p % 6; f = p / 6;
    } else {
      ox = p % ow; oy = (p / ow) % oh; f = p / (oh * ow);
    }

    float best = -1e30f;
    for (uint32_t dy = 0; dy < 2; ++dy)
      for (uint32_t dx = 0; dx < 2; ++dx) {
        const uint32_t at = ((f * a->h + oy * 2 + dy) * a->w + ox * 2 + dx) * a->c + ch;
        const float v = in[at];
        if (v > best) best = v;
      }
    const uint16_t h = m2_float_to_half(best);
    out[i] = h;
    out32[i] = m2_half_to_float(h);
  }
}

__global__ void m2_gap(m2_gap_args* __UNIFORM__ a) {
  const uint32_t total = a->frames * a->c;
  const float* in = reinterpret_cast<const float*>((uintptr_t)a->in);
  uint16_t* out = reinterpret_cast<uint16_t*>((uintptr_t)a->out);
  for (uint32_t i = m2_index(); i < total; i += m2_stride()) {
    const uint32_t f = i >> 6, ch = i & 63;
    float sum = 0.0f;
    for (uint32_t y = 0; y < a->h; ++y)
      for (uint32_t x = 0; x < a->w; ++x)
        sum += in[((f * a->h + y) * a->w + x) * a->c + ch];
    out[i] = m2_float_to_half(sum / (float)(a->h * a->w));
  }
}

__global__ void m2_bias32(m2_bias32_args* __UNIFORM__ a) {
  const uint32_t total = a->m * a->n;
  float* in = reinterpret_cast<float*>((uintptr_t)a->in);
  const float* bias = reinterpret_cast<const float*>((uintptr_t)a->bias);
  for (uint32_t i = m2_index(); i < total; i += m2_stride())
    in[i] += bias[i % a->m];
}

__global__ void m2_probe(m2_probe_args* __UNIFORM__ a) {
  const float* in = reinterpret_cast<const float*>((uintptr_t)a->in);
  float* out = reinterpret_cast<float*>((uintptr_t)a->out);
  for (uint32_t i = m2_index(); i < a->n; i += m2_stride())
    out[i] = m2_half_to_float(m2_float_to_half(in[i]));
}
