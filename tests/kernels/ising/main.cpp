// SIMT Ising gate: local fields and doubled energies, checked bit for bit
// against an exact integer CPU reference.
//
// The kernel is the SIMT path from docs/designs/ising_local_field_kernel.md.
// The reference uses the same column-major layout and the same integer
// arithmetic, but computes each field with a separate loop so a wrong kernel
// index cannot agree with it by construction.

#include <grx/grx.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

bool run_case(grxFunction_t fn, const grxDeviceProp_t& prop, int n, int b,
              unsigned seed, const char* label) {
  std::vector<int8_t> J((size_t)n * n, 0);
  std::vector<int8_t> h((size_t)n, 0);
  std::vector<int8_t> S((size_t)n * b, 0);

  unsigned state = seed;
  auto next = [&]() {
    state = state * 1664525u + 1013904223u;
    return state;
  };

  for (int i = 0; i < n; ++i) {
    for (int j = i + 1; j < n; ++j) {
      const int8_t value = (int8_t)((int)(next() % 255u) - 127);
      J[(size_t)i + (size_t)j * n] = value;
      J[(size_t)j + (size_t)i * n] = value;
    }
  }
  for (int i = 0; i < n; ++i)
    h[i] = (int8_t)((int)(next() % 255u) - 127);
  for (size_t i = 0; i < S.size(); ++i)
    S[i] = (int8_t)((next() & 1u) ? 1 : -1);

  // Keep at least one extreme product and one negative field in every case.
  if (n > 1) {
    J[(size_t)0 + (size_t)1 * n] = 127;
    J[(size_t)1 + (size_t)0 * n] = 127;
  }
  h[0] = -127;
  S[0] = -1;

  std::vector<int32_t> want_F;
  std::vector<int64_t> want_E2;
  reference(n, b, J, h, S, want_F, want_E2);

  void *dJ = nullptr, *dh = nullptr, *dS = nullptr, *dF = nullptr,
       *dE2 = nullptr;
  if (grxMalloc(&dJ, J.size()) != grxSuccess ||
      grxMalloc(&dh, h.size()) != grxSuccess ||
      grxMalloc(&dS, S.size()) != grxSuccess ||
      grxMalloc(&dF, want_F.size() * sizeof(int32_t)) != grxSuccess ||
      grxMalloc(&dE2, want_E2.size() * sizeof(int64_t)) != grxSuccess) {
    std::printf("  FAIL  %s (allocation)\n", label);
    grxFree(dJ); grxFree(dh); grxFree(dS); grxFree(dF); grxFree(dE2);
    return false;
  }

  bool ok = true;
  ok &= grxMemcpy(dJ, J.data(), J.size(), grxMemcpyDefault) == grxSuccess;
  ok &= grxMemcpy(dh, h.data(), h.size(), grxMemcpyDefault) == grxSuccess;
  ok &= grxMemcpy(dS, S.data(), S.size(), grxMemcpyDefault) == grxSuccess;
  if (!ok) {
    std::printf("  FAIL  %s (upload)\n", label);
    grxFree(dJ); grxFree(dh); grxFree(dS); grxFree(dF); grxFree(dE2);
    return false;
  }

  ising_args args{};
  args.j = (uint64_t)(uintptr_t)dJ;
  args.h = (uint64_t)(uintptr_t)dh;
  args.s = (uint64_t)(uintptr_t)dS;
  args.f = (uint64_t)(uintptr_t)dF;
  args.e2 = (uint64_t)(uintptr_t)dE2;
  args.n = (uint32_t)n;
  args.b = (uint32_t)b;

  const grxError_t launch = grxLaunchFunction(
      fn, dim3_t{(unsigned)b, 1, 1}, dim3_t{(unsigned)prop.warpSize, 1, 1},
      &args, sizeof(args), 0, nullptr);
  if (launch != grxSuccess) {
    std::printf("  FAIL  %s (launch: %s)\n", label, grxGetErrorString(launch));
    grxFree(dJ); grxFree(dh); grxFree(dS); grxFree(dF); grxFree(dE2);
    return false;
  }
  if (grxDeviceSynchronize() != grxSuccess) {
    std::printf("  FAIL  %s (synchronize)\n", label);
    grxFree(dJ); grxFree(dh); grxFree(dS); grxFree(dF); grxFree(dE2);
    return false;
  }

  std::vector<int32_t> got_F(want_F.size(), 0);
  std::vector<int64_t> got_E2(want_E2.size(), 0);
  ok &= grxMemcpy(got_F.data(), dF, got_F.size() * sizeof(int32_t),
                  grxMemcpyDefault) == grxSuccess;
  ok &= grxMemcpy(got_E2.data(), dE2, got_E2.size() * sizeof(int64_t),
                  grxMemcpyDefault) == grxSuccess;
  grxFree(dJ); grxFree(dh); grxFree(dS); grxFree(dF); grxFree(dE2);

  if (!ok) {
    std::printf("  FAIL  %s (readback)\n", label);
    return false;
  }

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
    std::printf("  FAIL  %s (%d wrong fields, %d wrong energies)\n", label,
                bad_F, bad_E2);
    return false;
  }

  std::printf("  ok    %s (N=%d, B=%d, warp=%d)\n", label, n, b,
              prop.warpSize);
  return true;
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
  grxFunction_t fn = nullptr;
  CHECK(grxModuleLoad(&mod, image));
  CHECK(grxModuleGetFunction(&fn, mod, "ising_simt"));

  std::printf("%s: warp %d, SIMT Ising gate\n", prop.name, prop.warpSize);

  std::printf("field guard:\n");
  const int64_t max_n = (INT32_MAX - 127) / 127;
  expect(field_guard(max_n), "the largest guarded N is accepted");
  expect(!field_guard(max_n + 1), "one spin past the guard is refused");

  std::printf("SIMT local fields and energies, bitwise against the CPU:\n");
  bool all = true;
  all &= run_case(fn, prop, 1, 1, 1u, "one spin, one candidate");
  all &= run_case(fn, prop, 7, 3, 2u, "ragged N, three candidates");
  all &= run_case(fn, prop, 16, 5, 3u, "two warp rounds, five candidates");
  all &= run_case(fn, prop, 33, 2, 4u, "N past one warp, two candidates");
  all &= run_case(fn, prop, 64, 4, 5u, "two spins per lane, four candidates");

  CHECK(grxModuleUnload(mod));

  if (!all || failures) {
    std::printf("FAILED (%d)\n", failures);
    return 1;
  }
  std::printf("PASSED\n");
  return 0;
}
