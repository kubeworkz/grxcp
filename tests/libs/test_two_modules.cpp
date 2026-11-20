// TWO IMAGES, TWO BASES, ONE PROCESS — cuda_mapping.md 7.13, step Z1.
//
// The claim. Every .vxbin used to be linked at one address, so a program could
// hold exactly one module and the second grxModuleLoad was refused with
// "address range overlaps with existing allocation". That is fatal to any CUDA
// program of size -- a framework holds many modules -- so it is the first
// blocker the ZLUDA plan checks (docs/designs/zluda_investigation_plan.md).
//
// The finding this tests. The loader never relocates: it maps an image at the
// min_vma the file carries. So an image can be loaded anywhere it was LINKED,
// and two images at two bases need nothing from the driver. What has to be true
// for that to be useful is that both stay resident and both keep working, which
// is what this file checks, in three parts:
//
//   1. BOTH LOAD, and they are two handles and two entry points. A second load
//      that is refused is exactly the failure the test exists to catch, so it is
//      reported as a failure and not as a skip.
//
//   2. THE NUMBERS, INTERLEAVED a, b, a, b -- never sequentially. A "fix" that
//      unloads the first image to make room for the second passes a sequential
//      test and fails the third launch, and unloading is the obvious thing to
//      reach for, so it is the thing worth catching.
//
//      The two images are built from one source with DIFFERENT CONSTANTS
//      (TWOMOD_SCALE / TWOMOD_BIAS), because two builds that compute the same
//      thing give the same numbers: a test that silently ran image A twice would
//      pass on correct-looking arithmetic. With different constants, the numbers
//      name which image answered.
//
//   3. THE FIRST IMAGE OUTLIVES THE SECOND. Unloading B must not free the range
//      A is still mapped at. A launch after that does not report an error -- the
//      function handle is still valid and the address is still an address -- so
//      this is checked by the numbers coming back right, not by a status code.
//
// What this file does NOT claim. Loads here are sequential. The concurrent-load
// race recorded at the top of include/grx/grx_runtime.h is a separate defect and
// this test does not exercise it.
//
// Exit codes: 0 pass, 1 fail, 77 skip (no device, or the two images were never
// built).

#include <grx/grx.h>

#include "two_modules_common.h"
#include "../unit/grx_test.h"

#include <cstdio>
#include <vector>

using grxtest::check;
using grxtest::section;

namespace {

constexpr uint32_t kN = 64;

// Quarter-integer inputs in [-2, 2] with integer scales and biases: every
// product and sum below is exact in binary32, so the comparison is exact rather
// than tolerant. Nothing here needs a tolerance and nothing here should get one.
constexpr float kScaleA = 2.0f, kBiasA = 0.0f;
constexpr float kScaleB = 3.0f, kBiasB = 5.0f;

struct Buf {
  void* p = nullptr;
  explicit Buf(size_t bytes) {
    if (grxMalloc(&p, bytes) != grxSuccess) p = nullptr;
  }
  ~Buf() { if (p) grxFree(p); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
};

void fill(std::vector<float>& v, unsigned seed) {
  for (size_t i = 0; i < v.size(); ++i) {
    seed = seed * 1664525u + 1013904223u;
    v[i] = (float)((int)(seed >> 16) % 17 - 8) * 0.25f;
  }
}

std::vector<float> reference(const std::vector<float>& in, float scale,
                             float bias) {
  std::vector<float> out(in.size());
  for (size_t i = 0; i < in.size(); ++i) out[i] = in[i] * scale + bias;
  return out;
}

// Exact comparison, and that is not laziness: see kScaleA above.
bool exact(const std::vector<float>& got, const std::vector<float>& want,
           const char* tag) {
  size_t at = (size_t)-1;
  for (size_t i = 0; i < want.size() && i < got.size(); ++i) {
    if (got[i] != want[i]) { at = i; break; }
  }
  if (at == (size_t)-1 && got.size() == want.size()) {
    std::printf("  ok    %s\n", tag);
    return true;
  }
  ++grxtest::failures();
  if (at == (size_t)-1) {
    std::printf("  FAIL  %s: %zu values back, %zu expected\n", tag, got.size(),
                want.size());
  } else {
    std::printf("  FAIL  %s: [%zu] got %.9g, want %.9g\n", tag, at,
                (double)got[at], (double)want[at]);
  }
  return false;
}

// One launch of `fn` over the shared buffers, then the numbers.
//
// Every failure path reports and returns false rather than exiting, because a
// launch that comes back wrong after the other image has been through is the
// interesting case and it must not stop the remaining rounds.
bool round(grxFunction_t fn, void* din, void* dout,
           const std::vector<float>& in, float scale, float bias,
           unsigned warp, const char* tag) {
  two_modules_args args{};
  args.n   = (uint32_t)in.size();
  args.in  = (uint64_t)(uintptr_t)din;
  args.out = (uint64_t)(uintptr_t)dout;

  const unsigned grid = (unsigned)((in.size() + warp - 1) / warp);
  grxError_t e = grxLaunchFunction(fn, dim3_t{grid, 1, 1}, dim3_t{warp, 1, 1},
                                  &args, sizeof(args), /*sharedMem=*/0,
                                  /*stream=*/nullptr);
  if (e != grxSuccess) {
    std::printf("  FAIL  %s: launch -> %s\n", tag, grxGetErrorString(e));
    ++grxtest::failures();
    return false;
  }
  e = grxDeviceSynchronize();
  if (e != grxSuccess) {
    std::printf("  FAIL  %s: synchronize -> %s\n", tag, grxGetErrorString(e));
    ++grxtest::failures();
    return false;
  }

  std::vector<float> got(in.size(), 0.0f);
  e = grxMemcpy(got.data(), dout, in.size() * sizeof(float),
                grxMemcpyDeviceToHost);
  if (e != grxSuccess) {
    std::printf("  FAIL  %s: read back -> %s\n", tag, grxGetErrorString(e));
    ++grxtest::failures();
    return false;
  }
  return exact(got, reference(in, scale, bias), tag);
}

bool readable(const char* path) {
  std::FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  std::fclose(f);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const char* path_a = (argc > 1) ? argv[1] : "two_modules_a.vxbin";
  const char* path_b = (argc > 2) ? argv[2] : "two_modules_b.vxbin";

  // A missing image is a skip, not a failure: without a device toolchain there
  // is no .vxbin at all, and reporting that as "two modules do not work" is the
  // wrong answer to the wrong question. The build command is printed because
  // running this binary by hand is how it usually starts.
  if (!readable(path_a) || !readable(path_b)) {
    std::printf("SKIPPED: %s not built\n"
                "  build the two images with:\n"
                "    ci/build_kernel.sh --slot 0 -D TWOMOD_SCALE=%g "
                "-D TWOMOD_BIAS=%g tests/libs/two_modules_kernel.cpp "
                "-o two_modules_a.vxbin\n"
                "    ci/build_kernel.sh --slot 1 -D TWOMOD_SCALE=%g "
                "-D TWOMOD_BIAS=%g tests/libs/two_modules_kernel.cpp "
                "-o two_modules_b.vxbin\n",
                readable(path_a) ? path_b : path_a, (double)kScaleA,
                (double)kBiasA, (double)kScaleB, (double)kBiasB);
    return 77;
  }

  int count = 0;
  if (grxGetDeviceCount(&count) != grxSuccess || count <= 0) {
    std::printf("no devices; skipping\n");
    return 77;
  }
  if (grxSetDevice(0) != grxSuccess) return 1;

  grxDeviceProp_t prop{};
  grxGetDeviceProperties(&prop, 0);
  const unsigned warp = prop.warpSize ? (unsigned)prop.warpSize : 1u;

  section("two images at two bases are both resident");
  grxModule_t ma = nullptr, mb = nullptr;
  if (grxModuleLoad(&ma, path_a) != grxSuccess) {
    std::printf("  FAIL  the first load was refused: %s\n", path_a);
    return 1;
  }
  if (grxModuleLoad(&mb, path_b) != grxSuccess) {
    // The whole point. Said in those words because the alternative reading --
    // "one of these images is broken" -- is what this failure used to look
    // like, and it cost a day.
    std::printf("  FAIL  the SECOND load was refused: %s\n"
                "        that is address overlap on a shared base, and it is\n"
                "        the gap (cuda_mapping.md 7.13) this test exists to\n"
                "        reopen. Check the two images report different min_vma:\n"
                "          od -An -tu8 -N16 %s %s\n",
                path_b, path_a, path_b);
    grxModuleUnload(ma);
    return 1;
  }
  check(ma != mb, "two distinct module handles");

  grxFunction_t fa = nullptr, fb = nullptr;
  check(grxModuleGetFunction(&fa, ma, "tagged_scale") == grxSuccess &&
            fa != nullptr,
        "the first module resolves its entry point");
  check(grxModuleGetFunction(&fb, mb, "tagged_scale") == grxSuccess &&
            fb != nullptr,
        "the second module resolves its entry point");
  if (!fa || !fb) {
    grxModuleUnload(mb);
    grxModuleUnload(ma);
    return grxtest::report();
  }
  check(fa != fb, "the two entry points are distinct, not one image twice");

  std::vector<float> in(kN);
  fill(in, 7u);
  Buf din(in.size() * sizeof(float)), dout(in.size() * sizeof(float));
  if (!din.p || !dout.p) {
    std::printf("  FAIL  allocation\n");
    grxModuleUnload(mb);
    grxModuleUnload(ma);
    return 1;
  }
  grxMemcpy(din.p, in.data(), in.size() * sizeof(float), grxMemcpyDefault);

  // The controls on the detector itself: if the two builds computed the same
  // thing, every check below would pass with one image loaded and the
  // interleaving would prove nothing at all.
  section("the two builds compute different things");
  check(reference(in, kScaleA, kBiasA) != reference(in, kScaleB, kBiasB),
        "the two references differ, so an image that ran the wrong one fails");

  section("interleaved launches, each against its own build");
  round(fa, din.p, dout.p, in, kScaleA, kBiasA, warp,
        "image A, before image B has been launched");
  round(fb, din.p, dout.p, in, kScaleB, kBiasB, warp,
        "image B, with image A resident");
  round(fa, din.p, dout.p, in, kScaleA, kBiasA, warp,
        "image A again, after image B has run");
  round(fb, din.p, dout.p, in, kScaleB, kBiasB, warp,
        "image B again, after image A has run");
  round(fa, din.p, dout.p, in, kScaleA, kBiasA, warp,
        "image A, third time");

  section("the first image outlives the second");
  grxModuleUnload(mb);
  round(fa, din.p, dout.p, in, kScaleA, kBiasA, warp,
        "image A after image B was unloaded");

  grxModuleUnload(ma);
  return grxtest::report();
}
