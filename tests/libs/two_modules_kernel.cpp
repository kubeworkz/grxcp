// One kernel, built twice, at two device bases.
//
// The scale and bias are BUILD-TIME constants on purpose. Two images of the same
// source would produce identical numbers, so a test that loaded the wrong one --
// or that lost the first to the second's load -- would pass on correct-looking
// arithmetic. Give the two builds different constants and the numbers say which
// image answered.
//
// ci/build_kernel.sh supplies them with -D TWOMOD_SCALE=.. -D TWOMOD_BIAS=..; the
// #error below is what stops a build that forgot them from quietly producing the
// same kernel twice.

#include <grx/device/grx_device.h>

#include "two_modules_common.h"

#ifndef TWOMOD_SCALE
#error "TWOMOD_SCALE is required: this kernel exists so that two builds of it differ"
#endif
#ifndef TWOMOD_BIAS
#error "TWOMOD_BIAS is required: this kernel exists so that two builds of it differ"
#endif

__global__ void tagged_scale(two_modules_args* __UNIFORM__ arg) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < arg->n) {
    const float* in  = reinterpret_cast<const float*>(arg->in);
    float*       out = reinterpret_cast<float*>(arg->out);
    out[i] = in[i] * (float)TWOMOD_SCALE + (float)TWOMOD_BIAS;
  }
}
