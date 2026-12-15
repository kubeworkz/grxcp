// Ising gate: local fields and doubled energies, checked bit for bit against
// one exact integer CPU reference.
//
// The SIMT path computes F = J * S and E2 in one kernel. The tensor path
// computes F with grxblasGemmEx on int8 inputs and int32 output, then computes
// E2 in a second kernel.

#include <grx/grx.h>
#include <grx/grxblas.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common.h"

#define CHECK(call)                                                      \
  do {                                                                   \
    grxError_t e_ = (call);                                              \
    if (e_ != grxSuccess) {                                              \
      std::fprintf(stderr, "%s -> %s (%s)\n", #call,                     \
                   grxGetErrorString(e_), grxGetErrorName(e_));          \
      return 1;                                                          \
    }                                                                    \
  } while (0)

#define CHECK_BLAS(call)                                                 \
  do {                                                                   \
    grxblasStatus_t b_ = (call);                                         \
    if (b_ != GRXBLAS_STATUS_SUCCESS) {                                  \
      std::fprintf(stderr, "%s -> %s\n", #call,                          \
                   grxblasGetStatusString(b_));                          \
      return 1;                                                          \
    }                                                                    \
  } while (0)

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
  std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

// The load-time guard from the proposal. The largest accepted N is the one
// where N * 127 + 127 still fits in int32.
bool field_guard(int64_t n) {
  return n * 127 + 127 <= INT32_MAX;
}

void reference(int n, int b, const std::vector<int8_t>& J,
               const std::vector<int8_t>& h, const std::vector<int8_t>& S,
               std::vector<int32_t>& F, std::vector<int64_t>& E2) {
  F.assign((size_t)n * b, 0);
  E2.assign((size_t)b, 0);

  for (int col = 0; col < b; ++col) {
    int64_t energy2 = 0;
    for (int i = 0; i < n; ++i) {
      int32_t field = 0;
      for (int j = 0; j < n; ++j)
        field += (int32_t)J[(size_t)i + (size_t)j * n] *
                 (int32_t)S[(size_t)j + (size_t)col * n];

      F[(size_t)i + (size_t)col * n] = field;
      const int32_t spin = (int32_t)S[(size_t)i + (size_t)col * n];
      energy2 -= (int64_t)spin * (int64_t)field;
      energy2 -= 2 * (int64_t)h[i] * (int64_t)spin;
    }
    E2[col] = energy2;
  }
}

struct Inputs {
  std::vector<int8_t> J, h, S;
};

Inputs make_inputs(int n, int b, unsigned seed) {
  Inputs in;
  in.J.assign((size_t)n * n, 0);
  in.h.assign((size_t)n, 0);
  in.S.assign((size_t)n * b, 0);

  unsigned state = seed;
  auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };

  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const int8_t value = (int8_t)((int)(next() % 255u) - 127);
      in.J[(size_t)i + (size_t)j * n] = value;
      in.J[(size_t)j + (size_t)i * n] = value;
    }
  }
  for (int i = 0; i < n; ++i)
    in.h[i] = (int8_t)((int)(next() % 255u) - 127);
  for (size_t i = 0; i < in.S.size(); ++i)
    in.S[i] = (int8_t)((next() & 1u) ? 1 : -1);

  // Keep at least one extreme product and one negative field in every case.
  if (n > 1) {
    in.J[(size_t)0 + (size_t)1 * n] = 127;
    in.J[(size_t)1 + (size_t)0 * n] = 127;
  }
  in.h[0] = -127;
  in.S[0] = -1;
  return in;
}

int8_t quantize_i8(float value, float scale) {
  const long code = std::lround((double)value / (double)scale);
  // The field guard assumes codes stay within [-127, 127].
  if (code > 127) return 127;
  if (code < -127) return -127;
  return (int8_t)code;
}

bool within_half_step(int8_t code, float value, float scale) {
  const double error =
      std::fabs((double)code * (double)scale - (double)value);
  return error <= 0.5 * (double)scale;
}

bool check_quantization_bound(float scale) {
  for (int k = -127; k <= 127; ++k) {
    const float value = (float)k * scale;
    const int8_t code = quantize_i8(value, scale);
    if (code != k || !within_half_step(code, value, scale)) return false;
  }

  unsigned state = 0x5eed1234u;
  auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };
  for (int i = 0; i < 4096; ++i) {
    const float steps = ((int)(next() % 25501u) - 12750) / 100.0f;
    const float value = steps * scale;
    const int8_t code = quantize_i8(value, scale);
    if (!within_half_step(code, value, scale)) return false;
  }
  return true;
}

struct FloatInputs {
  std::vector<float> J, h;
  std::vector<int8_t> S;
};

FloatInputs make_quantized_float_inputs(int n, int b, unsigned seed,
                                        float s_J, float s_h) {
  FloatInputs in;
  in.J.assign((size_t)n * n, 0.0f);
  in.h.assign((size_t)n, 0.0f);
  in.S.assign((size_t)n * b, 0);

  unsigned state = seed;
  auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };

  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const float steps = ((int)(next() % 25501u) - 12750) / 100.0f;
      const float value = steps * s_J;
      in.J[(size_t)i + (size_t)j * n] = value;
      in.J[(size_t)j + (size_t)i * n] = value;
    }
  }
  for (int i = 0; i < n; ++i) {
    const float steps = ((int)(next() % 25501u) - 12750) / 100.0f;
    in.h[i] = steps * s_h;
  }
  for (size_t i = 0; i < in.S.size(); ++i)
    in.S[i] = (int8_t)((next() & 1u) ? 1 : -1);

  if (n > 1) {
    in.J[(size_t)0 + (size_t)1 * n] = 127.4f * s_J;
    in.J[(size_t)1 + (size_t)0 * n] = 127.4f * s_J;
  }
  in.h[0] = -127.4f * s_h;
  return in;
}

bool pack_quantized(int n, int b, const FloatInputs& in, float s_J, float s_h,
                    Inputs& out, bool* half_step_ok) {
  if (n <= 0 || b <= 0 || !(s_J > 0.0f) || !(s_h > 0.0f) ||
      !field_guard(n))
    return false;
  if (in.J.size() != (size_t)n * n || in.h.size() != (size_t)n ||
      in.S.size() != (size_t)n * b)
    return false;

  out.J.resize(in.J.size());
  out.h.resize(in.h.size());
  out.S = in.S;
  bool bound = true;
  for (size_t i = 0; i < in.J.size(); ++i) {
    out.J[i] = quantize_i8(in.J[i], s_J);
    bound = bound && within_half_step(out.J[i], in.J[i], s_J);
  }
  for (size_t i = 0; i < in.h.size(); ++i) {
    out.h[i] = quantize_i8(in.h[i], s_h);
    bound = bound && within_half_step(out.h[i], in.h[i], s_h);
  }
  if (half_step_ok) *half_step_ok = bound;
  return true;
}

struct DeviceBuffer {
  void* ptr = nullptr;
  ~DeviceBuffer() { if (ptr) grxFree(ptr); }
  bool alloc(size_t bytes, bool physical) {
    grxError_t e = physical ? grxMallocPhysical(&ptr, bytes)
                            : grxMalloc(&ptr, bytes);
    return e == grxSuccess;
  }
};

struct HostBuffer {
  void* ptr = nullptr;
  ~HostBuffer() { if (ptr) grxFreeHost(ptr); }
  bool alloc(size_t bytes) {
    return grxMallocHost(&ptr, bytes) == grxSuccess;
  }
};

bool grx_failed(grxError_t e, const char* label, const char* stage) {
  if (e == grxSuccess) return false;
  std::printf("  FAIL  %s (%s: %s (%s))\n", label, stage,
              grxGetErrorString(e), grxGetErrorName(e));
  return true;
}

bool compare_results(const char* label, const char* path, int n, int b,
                     int warp, const std::vector<int32_t>& want_F,
                     const std::vector<int64_t>& want_E2,
                     const std::vector<int32_t>& got_F,
                     const std::vector<int64_t>& got_E2, float ms,
                     bool timed) {
  int bad_F = 0, bad_E2 = 0;
  for (size_t i = 0; i < want_F.size(); ++i) {
    if (got_F[i] != want_F[i]) {
      if (bad_F < 4)
        std::printf("        F[%zu] got %d want %d\n", i, got_F[i],
                    want_F[i]);
      ++bad_F;
    }
  }
  for (size_t i = 0; i < want_E2.size(); ++i) {
    if (got_E2[i] != want_E2[i]) {
      if (bad_E2 < 4)
        std::printf("        E2[%zu] got %lld want %lld\n", i,
                    (long long)got_E2[i], (long long)want_E2[i]);
      ++bad_E2;
    }
  }

  if (bad_F || bad_E2) {
    std::printf("  FAIL  %s [%s] (%d wrong fields, %d wrong energies)\n",
                label, path, bad_F, bad_E2);
    return false;
  }

  if (timed)
    std::printf("  ok    %s [%s] (N=%d, B=%d, warp=%d, %.3f ms)\n", label,
                path, n, b, warp, (double)ms);
  else
    std::printf("  ok    %s [%s] (N=%d, B=%d, warp=%d)\n", label, path, n, b,
                warp);
  return true;
}

bool run_simt_inputs(grxFunction_t fn, const grxDeviceProp_t& prop,
                     const Inputs& in, int n, int b, const char* label) {
  std::vector<int32_t> want_F;
  std::vector<int64_t> want_E2;
  reference(n, b, in.J, in.h, in.S, want_F, want_E2);

  DeviceBuffer dJ, dh, dS, dF, dE2;
  if (!dJ.alloc(in.J.size(), false) || !dh.alloc(in.h.size(), false) ||
      !dS.alloc(in.S.size(), false) ||
      !dF.alloc(want_F.size() * sizeof(int32_t), false) ||
      !dE2.alloc(want_E2.size() * sizeof(int64_t), false)) {
    std::printf("  FAIL  %s (allocation)\n", label);
    return false;
  }

  if (grx_failed(grxMemcpy(dJ.ptr, in.J.data(), in.J.size(),
                           grxMemcpyDefault), label, "upload J") ||
      grx_failed(grxMemcpy(dh.ptr, in.h.data(), in.h.size(),
                           grxMemcpyDefault), label, "upload h") ||
      grx_failed(grxMemcpy(dS.ptr, in.S.data(), in.S.size(),
                           grxMemcpyDefault), label, "upload S"))
    return false;

  ising_args args{};
  args.j = (uint64_t)(uintptr_t)dJ.ptr;
  args.h = (uint64_t)(uintptr_t)dh.ptr;
  args.s = (uint64_t)(uintptr_t)dS.ptr;
  args.f = (uint64_t)(uintptr_t)dF.ptr;
  args.e2 = (uint64_t)(uintptr_t)dE2.ptr;
  args.n = (uint32_t)n;
  args.b = (uint32_t)b;

  if (grx_failed(grxLaunchFunction(fn, dim3_t{(unsigned)b, 1, 1},
                                   dim3_t{(unsigned)prop.warpSize, 1, 1},
                                   &args, sizeof(args), 0, nullptr),
                 label, "launch") ||
      grx_failed(grxDeviceSynchronize(), label, "synchronize"))
    return false;

  std::vector<int32_t> got_F(want_F.size(), 0);
  std::vector<int64_t> got_E2(want_E2.size(), 0);
  if (grx_failed(grxMemcpy(got_F.data(), dF.ptr,
                           got_F.size() * sizeof(int32_t),
                           grxMemcpyDefault), label, "read F") ||
      grx_failed(grxMemcpy(got_E2.data(), dE2.ptr,
                           got_E2.size() * sizeof(int64_t),
                           grxMemcpyDefault), label, "read E2"))
    return false;

  return compare_results(label, "simt", n, b, prop.warpSize, want_F, want_E2,
                         got_F, got_E2, 0.0f, false);
}

bool run_simt_case(grxFunction_t fn, const grxDeviceProp_t& prop, int n, int b,
                   unsigned seed, const char* label) {
  return run_simt_inputs(fn, prop, make_inputs(n, b, seed), n, b, label);
}

enum class TensorRefusal {
  kNone,
  kNoKernelLaunch,
  kNoTensorCore,
  kNoInt8,
  kAnalog,
};

TensorRefusal tensor_refusal(const grxDeviceProp_t& prop, unsigned types) {
  if ((prop.capabilities & GRX_CAP_KERNEL_LAUNCH) == 0)
    return TensorRefusal::kNoKernelLaunch;
  if ((prop.capabilities & GRX_CAP_TENSOR_CORE) == 0)
    return TensorRefusal::kNoTensorCore;
  if ((types & GRXBLAS_TENSOR_INT8) == 0) return TensorRefusal::kNoInt8;
  if (prop.analogGemm.gemmIsAnalogEmulated != 0) return TensorRefusal::kAnalog;
  return TensorRefusal::kNone;
}

const char* refusal_text(TensorRefusal refusal) {
  switch (refusal) {
    case TensorRefusal::kNone: return "ready";
    case TensorRefusal::kNoKernelLaunch: return "the device cannot launch kernels";
    case TensorRefusal::kNoTensorCore: return "the device has no tensor core";
    case TensorRefusal::kNoInt8: return "the device reports no int8 tensor type";
    case TensorRefusal::kAnalog: return "gemmIsAnalogEmulated is not zero";
  }
  return "unknown";
}

const char* backend_name(grxBackend_t backend) {
  switch (backend) {
    case GRX_BACKEND_SIMX: return "GRX_BACKEND_SIMX";
    case GRX_BACKEND_RTLSIM: return "GRX_BACKEND_RTLSIM";
    case GRX_BACKEND_XRT: return "GRX_BACKEND_XRT";
    case GRX_BACKEND_OPAE: return "GRX_BACKEND_OPAE";
    case GRX_BACKEND_GEM5: return "GRX_BACKEND_GEM5";
    case GRX_BACKEND_SILICON: return "GRX_BACKEND_SILICON";
    case GRX_BACKEND_MODEL: return "GRX_BACKEND_MODEL";
  }
  return "GRX_BACKEND_UNKNOWN";
}

bool run_tensor_inputs(grxFunction_t energy_fn, grxblasHandle_t blas,
                       grxStream_t stream, grxEvent_t start, grxEvent_t stop,
                       const grxDeviceProp_t& prop, const Inputs& in, int n,
                       int b, const char* label) {
  std::vector<int32_t> want_F;
  std::vector<int64_t> want_E2;
  reference(n, b, in.J, in.h, in.S, want_F, want_E2);

  DeviceBuffer dJ, dh, dS, dF, dE2;
  HostBuffer pJ, ph, pS;
  if (!dJ.alloc(in.J.size(), true) || !dh.alloc(in.h.size(), false) ||
      !dS.alloc(in.S.size(), true) ||
      !dF.alloc(want_F.size() * sizeof(int32_t), false) ||
      !dE2.alloc(want_E2.size() * sizeof(int64_t), false) ||
      !pJ.alloc(in.J.size()) || !ph.alloc(in.h.size()) ||
      !pS.alloc(in.S.size())) {
    std::printf("  FAIL  %s (allocation)\n", label);
    return false;
  }
  std::memcpy(pJ.ptr, in.J.data(), in.J.size());
  std::memcpy(ph.ptr, in.h.data(), in.h.size());
  std::memcpy(pS.ptr, in.S.data(), in.S.size());

  if (grx_failed(grxMemcpyAsync(dJ.ptr, pJ.ptr, in.J.size(),
                                grxMemcpyHostToDevice, stream),
                 label, "upload J") ||
      grx_failed(grxMemcpyAsync(dh.ptr, ph.ptr, in.h.size(),
                                grxMemcpyHostToDevice, stream),
                 label, "upload h") ||
      grx_failed(grxMemcpyAsync(dS.ptr, pS.ptr, in.S.size(),
                                grxMemcpyHostToDevice, stream),
                 label, "upload S") ||
      grx_failed(grxEventRecord(start, stream), label, "record start"))
    return false;

  const float alpha = 1.0f, beta = 0.0f;
  const grxblasStatus_t gs = grxblasGemmEx(
      blas, GRXBLAS_OP_N, GRXBLAS_OP_N, n, b, n, &alpha, dJ.ptr, GRX_R_8I, n,
      dS.ptr, GRX_R_8I, n, &beta, dF.ptr, GRX_R_32I, n);
  if (gs != GRXBLAS_STATUS_SUCCESS) {
    std::printf("  FAIL  %s (grxblasGemmEx: %s)\n", label,
                grxblasGetStatusString(gs));
    return false;
  }

  ising_energy_args args{};
  args.h = (uint64_t)(uintptr_t)dh.ptr;
  args.s = (uint64_t)(uintptr_t)dS.ptr;
  args.f = (uint64_t)(uintptr_t)dF.ptr;
  args.e2 = (uint64_t)(uintptr_t)dE2.ptr;
  args.n = (uint32_t)n;
  args.b = (uint32_t)b;

  if (grx_failed(grxLaunchFunction(energy_fn, dim3_t{(unsigned)b, 1, 1},
                                   dim3_t{(unsigned)prop.warpSize, 1, 1},
                                   &args, sizeof(args), 0, stream),
                 label, "energy launch") ||
      grx_failed(grxEventRecord(stop, stream), label, "record stop") ||
      grx_failed(grxStreamSynchronize(stream), label, "stream synchronize") ||
      grx_failed(grxEventSynchronize(stop), label, "event synchronize"))
    return false;

  float ms = 0.0f;
  if (grx_failed(grxEventElapsedTime(&ms, start, stop), label,
                 "event elapsed"))
    return false;

  std::vector<int32_t> got_F(want_F.size(), 0);
  std::vector<int64_t> got_E2(want_E2.size(), 0);
  if (grx_failed(grxMemcpy(got_F.data(), dF.ptr,
                           got_F.size() * sizeof(int32_t),
                           grxMemcpyDeviceToHost), label, "read F") ||
      grx_failed(grxMemcpy(got_E2.data(), dE2.ptr,
                           got_E2.size() * sizeof(int64_t),
                           grxMemcpyDeviceToHost), label, "read E2"))
    return false;

  return compare_results(label, "tensor", n, b, prop.warpSize, want_F, want_E2,
                         got_F, got_E2, ms, true);
}

bool run_tensor_case(grxFunction_t energy_fn, grxblasHandle_t blas,
                     grxStream_t stream, grxEvent_t start, grxEvent_t stop,
                     const grxDeviceProp_t& prop, int n, int b, unsigned seed,
                     const char* label) {
  return run_tensor_inputs(energy_fn, blas, stream, start, stop, prop,
                           make_inputs(n, b, seed), n, b, label);
}

bool run_tensor_path(grxFunction_t energy_fn, grxblasHandle_t blas,
                     const grxDeviceProp_t& prop, const Inputs& quantized,
                     int quantized_n, int quantized_b, bool quantized_ok) {
  grxStream_t stream = nullptr;
  grxEvent_t start = nullptr, stop = nullptr;
  auto release = [&]() {
    if (stop) { grxEventDestroy(stop); stop = nullptr; }
    if (start) { grxEventDestroy(start); start = nullptr; }
    if (stream) { grxStreamDestroy(stream); stream = nullptr; }
  };

  if (grx_failed(grxStreamCreate(&stream), "tensor setup",
                 "grxStreamCreate"))
    return false;
  if (grx_failed(grxEventCreate(&start), "tensor setup",
                 "grxEventCreate start")) {
    release();
    return false;
  }
  if (grx_failed(grxEventCreate(&stop), "tensor setup",
                 "grxEventCreate stop")) {
    release();
    return false;
  }
  const grxblasStatus_t bs = grxblasSetStream(blas, stream);
  if (bs != GRXBLAS_STATUS_SUCCESS) {
    std::printf("  FAIL  tensor setup (grxblasSetStream: %s)\n",
                grxblasGetStatusString(bs));
    release();
    return false;
  }

  grxblasEngine_t engine = GRXBLAS_ENGINE_NONE;
  int engine_device = -1;
  const grxblasStatus_t qe = grxblasGetGemmEngine(
      blas, 1, 1, 1, GRX_R_8I, GRX_R_8I, GRX_R_32I, &engine, &engine_device);
  if (qe != GRXBLAS_STATUS_SUCCESS) {
    std::printf("  FAIL  tensor setup (grxblasGetGemmEngine: %s)\n",
                grxblasGetStatusString(qe));
    release();
    return false;
  }
  std::printf("  backend %s, warp %d, gemmIsAnalogEmulated %d, engine %s "
              "(device %d), event timing %s\n",
              backend_name(prop.backend), prop.warpSize,
              prop.analogGemm.gemmIsAnalogEmulated,
              grxblasGetEngineString(engine), engine_device,
              prop.eventTimingIsDeviceSide ? "device-side"
                                           : "host clock, not device-side");

  bool all = true;
  all &= run_tensor_case(energy_fn, blas, stream, start, stop, prop, 1, 1, 1u,
                         "one spin, one candidate");
  all &= run_tensor_case(energy_fn, blas, stream, start, stop, prop, 7, 3, 2u,
                         "ragged N, three candidates");
  all &= run_tensor_case(energy_fn, blas, stream, start, stop, prop, 16, 5,
                         3u, "two warp rounds, five candidates");
  all &= run_tensor_case(energy_fn, blas, stream, start, stop, prop, 33, 2,
                         4u, "N past one warp, two candidates");
  all &= run_tensor_case(energy_fn, blas, stream, start, stop, prop, 64, 4,
                         5u, "two spins per lane, four candidates");
  if (quantized_ok)
    all &= run_tensor_inputs(energy_fn, blas, stream, start, stop, prop,
                             quantized, quantized_n, quantized_b,
                             "quantized J and h");

  bool ok = all;
  if (grx_failed(grxEventDestroy(stop), "tensor teardown",
                 "grxEventDestroy stop"))
    ok = false;
  if (grx_failed(grxEventDestroy(start), "tensor teardown",
                 "grxEventDestroy start"))
    ok = false;
  if (grx_failed(grxStreamDestroy(stream), "tensor teardown",
                 "grxStreamDestroy"))
    ok = false;
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  const char* image = (argc > 1) ? argv[1] : "ising.vxbin";

  int count = 0;
  CHECK(grxGetDeviceCount(&count));
  if (count == 0) {
    std::fprintf(stderr, "no devices\n");
    return 77;
  }
  CHECK(grxSetDevice(0));

  grxDeviceProp_t prop{};
  CHECK(grxGetDeviceProperties(&prop, 0));
  if (prop.warpSize <= 0) {
    std::printf("SKIPPED: device reports no warp width\n");
    return 77;
  }

  grxModule_t mod = nullptr;
  grxFunction_t simt_fn = nullptr, energy_fn = nullptr;
  CHECK(grxModuleLoad(&mod, image));
  CHECK(grxModuleGetFunction(&simt_fn, mod, "ising_simt"));
  CHECK(grxModuleGetFunction(&energy_fn, mod, "ising_energy"));

  std::printf("%s: warp %d, Ising gate\n", prop.name, prop.warpSize);

  std::printf("field guard:\n");
  const int64_t max_n = (INT32_MAX - 127) / 127;
  expect(field_guard(max_n), "the largest guarded N is accepted");
  expect(!field_guard(max_n + 1), "one spin past the guard is refused");
  Inputs scratch;
  expect(!pack_quantized((int)(max_n + 1), 1, FloatInputs{}, 1.0f, 1.0f,
                         scratch, nullptr),
         "the host packer refuses N past the guard");

  std::printf("tensor capability guard:\n");
  grxDeviceProp_t guard_prop = prop;
  guard_prop.capabilities = GRX_CAP_KERNEL_LAUNCH | GRX_CAP_TENSOR_CORE;
  guard_prop.analogGemm.gemmIsAnalogEmulated = 0;
  grxDeviceProp_t no_launch = guard_prop;
  no_launch.capabilities &= ~GRX_CAP_KERNEL_LAUNCH;
  expect(tensor_refusal(no_launch, GRXBLAS_TENSOR_INT8) ==
             TensorRefusal::kNoKernelLaunch,
         "a device without kernel launch refuses the tensor path");
  expect(tensor_refusal(guard_prop, GRXBLAS_TENSOR_FP16) ==
             TensorRefusal::kNoInt8,
         "a device without int8 refuses the tensor path");
  grxDeviceProp_t no_tensor = guard_prop;
  no_tensor.capabilities &= ~GRX_CAP_TENSOR_CORE;
  expect(tensor_refusal(no_tensor, GRXBLAS_TENSOR_INT8) ==
             TensorRefusal::kNoTensorCore,
         "a device without a tensor core refuses the tensor path");
  grxDeviceProp_t analog = guard_prop;
  analog.analogGemm.gemmIsAnalogEmulated = 1;
  expect(tensor_refusal(analog, GRXBLAS_TENSOR_INT8) ==
             TensorRefusal::kAnalog,
         "gemmIsAnalogEmulated = 1 refuses the tensor path");
  analog.analogGemm.gemmIsAnalogEmulated = -1;
  expect(tensor_refusal(analog, GRXBLAS_TENSOR_INT8) ==
             TensorRefusal::kAnalog,
         "gemmIsAnalogEmulated = -1 refuses the tensor path");

  const float s_J = 0.03125f, s_h = 0.015625f;
  const int qn = 16, qb = 3;
  std::printf("quantization:\n");
  expect(check_quantization_bound(s_J),
         "J stays within half a step over [-127.5, 127.5] steps");
  expect(check_quantization_bound(s_h),
         "h stays within half a step over [-127.5, 127.5] steps");
  expect(quantize_i8(0.49f * s_J, s_J) == 0 &&
             quantize_i8(0.51f * s_J, s_J) == 1 &&
             quantize_i8(-0.49f * s_J, s_J) == 0 &&
             quantize_i8(-0.51f * s_J, s_J) == -1,
         "rounding picks the nearest code on both sides of zero");
  expect(quantize_i8(200.0f * s_J, s_J) == 127 &&
             quantize_i8(-200.0f * s_J, s_J) == -127,
         "codes outside the range clamp to [-127, 127]");
  const FloatInputs qfloat =
      make_quantized_float_inputs(qn, qb, 7u, s_J, s_h);
  Inputs qin;
  bool qbound = false;
  const bool qpacked =
      pack_quantized(qn, qb, qfloat, s_J, s_h, qin, &qbound);
  expect(qpacked && qbound,
         "the host packer keeps quantized J and h within half a step");

  std::printf("SIMT local fields and energies, bitwise against the CPU:\n");
  bool all = true;
  all &= run_simt_case(simt_fn, prop, 1, 1, 1u, "one spin, one candidate");
  all &= run_simt_case(simt_fn, prop, 7, 3, 2u, "ragged N, three candidates");
  all &= run_simt_case(simt_fn, prop, 16, 5, 3u,
                       "two warp rounds, five candidates");
  all &= run_simt_case(simt_fn, prop, 33, 2, 4u,
                       "N past one warp, two candidates");
  all &= run_simt_case(simt_fn, prop, 64, 4, 5u,
                       "two spins per lane, four candidates");
  if (qpacked && qbound)
    all &= run_simt_inputs(simt_fn, prop, qin, qn, qb,
                           "quantized J and h");

  std::printf("tensor local fields and energies, bitwise against the CPU:\n");
  grxblasHandle_t blas = nullptr;
  CHECK_BLAS(grxblasCreate(&blas));
  unsigned types = 0;
  const grxblasStatus_t q = grxblasGetTensorTypes(blas, &types);
  if (q == GRXBLAS_STATUS_ARCH_MISMATCH ||
      q == GRXBLAS_STATUS_NOT_INITIALIZED) {
    std::printf("  SKIPPED: tensor path: %s\n", grxblasGetStatusString(q));
  } else if (q != GRXBLAS_STATUS_SUCCESS) {
    std::printf("  FAIL  grxblasGetTensorTypes: %s\n",
                grxblasGetStatusString(q));
    all = false;
  } else {
    const TensorRefusal refusal = tensor_refusal(prop, types);
    if (refusal != TensorRefusal::kNone) {
      std::printf("  SKIPPED: tensor path refused: %s\n",
                  refusal_text(refusal));
    } else {
      all &= run_tensor_path(energy_fn, blas, prop, qin, qn, qb,
                             qpacked && qbound);
    }
  }

  bool ok = all && failures == 0;
  if (grxblasDestroy(blas) != GRXBLAS_STATUS_SUCCESS) {
    std::printf("  FAIL  grxblasDestroy\n");
    ok = false;
  }
  if (grxModuleUnload(mod) != grxSuccess) {
    std::printf("  FAIL  grxModuleUnload\n");
    ok = false;
  }

  if (!ok) {
    std::printf("FAILED (%d)\n", failures);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
