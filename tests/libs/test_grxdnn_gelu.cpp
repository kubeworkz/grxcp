// GELU and the bias broadcast, against PyTorch — and the accuracy of the
// device's own transcendentals, MEASURED.
//
// The device build is -nostdlib, so grxDNN carries its own exp, and erf and
// tanh are built on top of it. GELU is the only op that uses them, which makes
// this gate the only place their error is visible. It therefore prints the
// worst deviation it observes rather than only passing or failing, so the
// numbers in src/libs/grxdnn/kernels/elementwise.cpp are a record of a
// measurement and not a quotation from a table.
//
// That distinction is not academic here. dev_rsqrt shipped with a comment
// claiming "about 2e-6 relative" for the 0x5f3759df estimate with one Newton
// step, which is really 1.7e-3, and it took every layer-norm case failing at
// once to catch it. A&S 7.1.26 quotes 1.5e-7 for erf's polynomial; what this
// implementation delivers is that plus whatever dev_exp contributes plus fp32
// rounding, and only a measurement knows which of those dominates.
//
// WATCHED FAILING, two ways:
//
//   bias indexed by ROW instead of column   worst |diff| 3.76, and the
//                                           row-invariance control fails too
//   the two GELU modes swapped              both form checks fail by exactly
//                                           4.73e-04 -- the spread between the
//                                           forms, so the gate is sensitive
//                                           precisely where they differ
//
// The second ablation leaves "the two forms differ" PASSING, which is correct
// and worth saying: that check catches a mode argument being ignored, not one
// being inverted. The per-form comparisons catch inversion. Neither check
// covers the other, which is why both are here.
//
// TWO FORMS, CHECKED SEPARATELY, AND CHECKED TO DIFFER. The exact and tanh
// GELUs are different functions — the reference script measures their spread at
// 4.73e-04, three orders of magnitude above this gate's tolerance — so a run
// that passed both against the same expected values would mean the mode
// argument was being ignored. The last section checks the device produces
// genuinely different answers for the two modes, which is what makes the other
// two sections evidence.
//
// THE BATCHED BIAS IS CHECKED BITWISE against a CPU reference, not against
// PyTorch. It is a single float add per element, so there is no accumulation
// order to excuse a tolerance: the device and the host must produce the same
// bits. The cases cover the QKV head layout, padded leading dimensions and
// batch gaps, in-place output, a broadcast bias, and the probe capacity the
// shared kernel's grid.y launch needs.

#include <grx/grx.h>
#include <grx/grxdnn.h>

#include "../unit/grx_test.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using grxtest::check;
using grxtest::section;

namespace {

constexpr uint32_t kMagic = 0x554C4547u;   // 'GELU'
constexpr uint32_t kVersion = 1u;

struct Ref {
  uint32_t rows = 0, cols = 0;
  std::vector<float> x, exact, tanh_, bias, biased;
};

bool load_ref(const char* path, Ref* r) {
  std::FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  uint32_t magic = 0, version = 0;
  auto u32 = [&](uint32_t* v) { return std::fread(v, sizeof(*v), 1, f) == 1; };
  if (!u32(&magic) || !u32(&version) || !u32(&r->rows) || !u32(&r->cols) ||
      magic != kMagic || version != kVersion || r->rows == 0 || r->cols == 0) {
    std::fclose(f);
    return false;
  }
  const size_t n = (size_t)r->rows * r->cols;
  auto vec = [&](std::vector<float>* v, size_t count) {
    v->resize(count);
    return std::fread(v->data(), sizeof(float), count, f) == count;
  };
  const bool ok = vec(&r->x, n) && vec(&r->exact, n) && vec(&r->tanh_, n) &&
                  vec(&r->bias, r->cols) && vec(&r->biased, n);
  std::fclose(f);
  return ok;
}

struct Buf {
  void* p = nullptr;
  explicit Buf(size_t bytes) { if (grxMalloc(&p, bytes) != grxSuccess) p = nullptr; }
  ~Buf() { if (p) grxFree(p); }
  Buf(const Buf&) = delete;
  Buf& operator=(const Buf&) = delete;
};

// Worst absolute deviation, and where. Absolute rather than relative because
// GELU's output passes through zero: a relative bound there divides by nothing
// and reports enormous errors for values that are correct to the last bit.
double worst_abs(const std::vector<float>& got, const std::vector<float>& want,
                 size_t* at) {
  double worst = 0.0;
  *at = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const double d = std::fabs((double)got[i] - (double)want[i]);
    if (d > worst) { worst = d; *at = i; }
  }
  return worst;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(),
                                   a.size() * sizeof(float)) == 0);
}

void fill_values(std::vector<float>* v, uint32_t seed) {
  for (size_t i = 0; i < v->size(); ++i) {
    seed = seed * 1664525u + 1013904223u;
    const int k = (int)((seed >> 16) % 4001u) - 2000;
    (*v)[i] = (float)k * 0.001f;
  }
}

// The CPU reference for the batched broadcast. It starts from the caller's
// output buffer so untouched padding and batch gaps are compared too.
std::vector<float> cpu_bias_batched(
    int batch, int rows, int cols, int ldx, int ldy,
    long long stride_x, long long stride_bias, long long stride_y,
    const std::vector<float>& x, const std::vector<float>& bias,
    const std::vector<float>& y_init) {
  std::vector<float> y = y_init;
  for (int b = 0; b < batch; ++b) {
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < cols; ++j) {
        const size_t xi = (size_t)((long long)b * stride_x +
                                   (long long)r * ldx + j);
        const size_t bi = (size_t)((long long)b * stride_bias + j);
        const size_t yi = (size_t)((long long)b * stride_y +
                                   (long long)r * ldy + j);
        y[yi] = x[xi] + bias[bi];
      }
    }
  }
  return y;
}

bool run_bias_batched_case(grxdnnHandle_t h, const char* what,
                           int batch, int rows, int cols, int ldx, int ldy,
                           long long stride_x, long long stride_bias,
                           long long stride_y, bool in_place, uint32_t seed) {
  const long long nx_ll = (long long)(batch - 1) * stride_x +
                          (long long)(rows - 1) * ldx + cols;
  const long long nb_ll = (long long)(batch - 1) * stride_bias + cols;
  const long long ny_ll = (long long)(batch - 1) * stride_y +
                          (long long)(rows - 1) * ldy + cols;
  if (nx_ll <= 0 || nb_ll <= 0 || ny_ll <= 0) return false;
  const size_t nx = (size_t)nx_ll, nb = (size_t)nb_ll, ny = (size_t)ny_ll;

  std::vector<float> hx(nx), hb(nb), hy(ny, 4242.5f);
  fill_values(&hx, seed);
  fill_values(&hb, seed ^ 0x9e3779b9u);
  if (in_place) {
    if (nx != ny) {
      std::printf("  FAIL  %s: in-place case has different input and output sizes\n",
                  what);
      return false;
    }
    hy = hx;
  }

  Buf dx(nx * sizeof(float)), db(nb * sizeof(float)),
      dy(in_place ? 0 : ny * sizeof(float));
  if (!dx.p || !db.p || (!in_place && !dy.p)) {
    std::printf("  FAIL  %s: allocation failed\n", what);
    return false;
  }
  grxMemcpy(dx.p, hx.data(), nx * sizeof(float), grxMemcpyDefault);
  grxMemcpy(db.p, hb.data(), nb * sizeof(float), grxMemcpyDefault);
  float* out = in_place ? (float*)dx.p : (float*)dy.p;
  if (!in_place) grxMemcpy(dy.p, hy.data(), ny * sizeof(float), grxMemcpyDefault);

  const grxdnnStatus_t st = grxdnnAddBiasBatchedForward(
      h, batch, rows, cols, (const float*)dx.p, ldx, stride_x,
      (const float*)db.p, stride_bias, out, ldy, stride_y);
  if (st != GRXDNN_STATUS_SUCCESS) {
    std::printf("  FAIL  %s: %s\n", what, grxdnnGetStatusString(st));
    return false;
  }
  if (grxDeviceSynchronize() != grxSuccess) {
    std::printf("  FAIL  %s: device synchronisation failed\n", what);
    return false;
  }

  std::vector<float> got(ny);
  grxMemcpy(got.data(), out, ny * sizeof(float), grxMemcpyDefault);
  const std::vector<float> want = cpu_bias_batched(
      batch, rows, cols, ldx, ldy, stride_x, stride_bias, stride_y,
      hx, hb, hy);
  if (!same_bits(got, want)) {
    size_t at = 0;
    while (at < got.size()) {
      uint32_t a = 0, b = 0;
      std::memcpy(&a, &got[at], sizeof(a));
      std::memcpy(&b, &want[at], sizeof(b));
      if (a != b) break;
      ++at;
    }
    uint32_t gb = 0, wb = 0;
    if (at < got.size()) {
      std::memcpy(&gb, &got[at], sizeof(gb));
      std::memcpy(&wb, &want[at], sizeof(wb));
    }
    std::printf("  FAIL  %s: first difference at [%zu], bits %08x vs %08x\n",
                what, at, gb, wb);
    return false;
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  const char* path = (argc > 1) ? argv[1] : std::getenv("GRXDNN_GELU_REF");
  if (!path) path = "gelu_ref.bin";

  Ref ref;
  if (!load_ref(path, &ref)) {
    std::printf("cannot read reference vectors from %s\n"
                "  regenerate with: python3 tests/libs/gelu_ref.py "
                "--write tests/libs/gelu_ref.bin\n", path);
    return 1;
  }

  int count = 0;
  if (grxGetDeviceCount(&count) != grxSuccess || count <= 0) {
    std::printf("no devices; skipping\n");
    return 77;
  }
  if (grxSetDevice(0) != grxSuccess) return 1;

  grxdnnHandle_t h = nullptr;
  if (grxdnnCreate(&h) != GRXDNN_STATUS_SUCCESS) return 1;

  const int rows = (int)ref.rows, cols = (int)ref.cols;
  const size_t n = ref.x.size();
  const size_t bytes = n * sizeof(float);

  Buf dx(bytes), dy(bytes), db(ref.cols * sizeof(float));
  if (!dx.p || !dy.p || !db.p) {
    std::printf("allocation failed\n");
    grxdnnDestroy(h);
    return 1;
  }
  grxMemcpy(dx.p, ref.x.data(), bytes, grxMemcpyDefault);
  grxMemcpy(db.p, ref.bias.data(), ref.cols * sizeof(float), grxMemcpyDefault);

  // Probe before claiming anything: no toolchain means no .vxbin, and every
  // case below would fail identically.
  {
    const grxdnnStatus_t probe = grxdnnGeluForward(
        h, 1, 1, (const float*)dx.p, 1, GRXDNN_GELU_EXACT, (float*)dy.p, 1);
    if (probe == GRXDNN_STATUS_NOT_INITIALIZED ||
        probe == GRXDNN_STATUS_KERNEL_NOT_FOUND) {
      std::printf("grxdnn gelu kernel not found; skipping\n");
      grxdnnDestroy(h);
      return 77;
    }
  }

  std::vector<float> got_exact(n), got_tanh(n), got_bias(n);

  section("GELU against PyTorch, swept over [-1000, 1000]");
  // 2e-6 absolute. Chosen from the measurement below, with room: the observed
  // worst is well under it, and the bound is stated in absolute terms because
  // GELU crosses zero.
  const double tol = 2e-6;
  {
    check(grxdnnGeluForward(h, rows, cols, (const float*)dx.p, cols,
                            GRXDNN_GELU_EXACT, (float*)dy.p, cols) ==
              GRXDNN_STATUS_SUCCESS,
          "the exact (erf) form runs");
    grxMemcpy(got_exact.data(), dy.p, bytes, grxMemcpyDefault);
    size_t at = 0;
    const double w = worst_abs(got_exact, ref.exact, &at);
    std::printf("  %s  exact form: worst |diff| %.3g at x = %.6g\n",
                w <= tol ? "ok  " : "FAIL", w, (double)ref.x[at]);
    if (w > tol) ++grxtest::failures();
  }
  {
    check(grxdnnGeluForward(h, rows, cols, (const float*)dx.p, cols,
                            GRXDNN_GELU_TANH, (float*)dy.p, cols) ==
              GRXDNN_STATUS_SUCCESS,
          "the tanh form runs");
    grxMemcpy(got_tanh.data(), dy.p, bytes, grxMemcpyDefault);
    size_t at = 0;
    const double w = worst_abs(got_tanh, ref.tanh_, &at);
    std::printf("  %s  tanh form:  worst |diff| %.3g at x = %.6g\n",
                w <= tol ? "ok  " : "FAIL", w, (double)ref.x[at]);
    if (w > tol) ++grxtest::failures();
  }

  section("the mode argument is not being ignored");
  {
    // The reference script measured the two forms 4.73e-04 apart. If the device
    // produced the same numbers for both modes, everything above would still
    // pass while the mode argument did nothing.
    size_t at = 0;
    const double spread = worst_abs(got_exact, got_tanh, &at);
    std::printf("        the device's two forms differ by up to %.3g "
                "(at x = %.6g)\n", spread, (double)ref.x[at]);
    check(spread > 1e-4,
          "the two GELU forms produce measurably different answers");
  }

  section("bias broadcast");
  {
    check(grxdnnAddBiasForward(h, rows, cols, (const float*)dx.p, cols,
                               (const float*)db.p, (float*)dy.p, cols) ==
              GRXDNN_STATUS_SUCCESS,
          "the bias add runs");
    grxMemcpy(got_bias.data(), dy.p, bytes, grxMemcpyDefault);
    size_t at = 0;
    const double w = worst_abs(got_bias, ref.biased, &at);
    // A sum of two floats, so any deviation beyond rounding on the larger
    // operand is a wrong index rather than an accuracy question. The sweep
    // reaches 1000, whose ulp is about 6e-5.
    const double btol = 1e-4;
    std::printf("  %s  x + bias: worst |diff| %.3g\n",
                w <= btol ? "ok  " : "FAIL", w);
    if (w > btol) ++grxtest::failures();

    // The bias must vary along the COLUMN and be constant down rows. Adding a
    // bias indexed by row instead would still produce plausible numbers, so it
    // is checked directly: two different rows must have received the same
    // bias vector.
    bool same = true;
    for (int j = 0; j < cols && same; ++j) {
      const double d0 = (double)got_bias[j] - (double)ref.x[j];
      const double d1 = (double)got_bias[(size_t)(rows - 1) * cols + j] -
                        (double)ref.x[(size_t)(rows - 1) * cols + j];
      if (std::fabs(d0 - d1) > 1e-4) same = false;
    }
    check(same, "the same bias vector reached the first and last rows");
  }

  section("batched bias against a CPU reference, bitwise");
  {
    // QKV head layout: three heads, each a contiguous S x Dh slice, with the
    // bias advancing by one head slice per batch member.
    check(run_bias_batched_case(h, "QKV heads 3x4x5", 3, 4, 5, 5, 5,
                                20, 5, 20, false, 0x51u),
          "batched bias matches the CPU reference bitwise (QKV layout)");
    // Padded leading dimensions, gaps between batch members, and a row longer
    // than a warp: every stride in the argument block is exercised.
    check(run_bias_batched_case(h, "padded 2x3x17", 2, 3, 17, 21, 20,
                                67, 20, 65, false, 0x52u),
          "batched bias matches the CPU reference bitwise (padded strides)");
    // In place, with the same batch stride on input and output.
    check(run_bias_batched_case(h, "in place 3x2x9", 3, 2, 9, 12, 12,
                                24, 9, 24, true, 0x53u),
          "batched bias matches the CPU reference bitwise (in place)");
    // A zero bias stride broadcasts one vector to every batch member.
    check(run_bias_batched_case(h, "broadcast bias 2x3x8", 2, 3, 8, 8, 8,
                                24, 0, 24, false, 0x54u),
          "batched bias matches the CPU reference bitwise (broadcast bias)");
  }

  section("batched bias probe capacity");
  {
    const int batch = 3, brows = 4, bcols = 5;
    const int per_batch = grxdnnCycleSlotsNeeded(h, brows);
    const int slots = per_batch * batch;
    check(per_batch > 0 && slots > 0,
          "the batched call reports a positive slot count");

    grxCycleSlot* dslots = nullptr;
    if (grxMalloc((void**)&dslots, (size_t)slots * sizeof(grxCycleSlot)) !=
        grxSuccess) {
      check(false, "could not allocate the batched probe slots");
    } else {
      grxMemset(dslots, 0, (size_t)slots * sizeof(grxCycleSlot));
      const float* bx = (const float*)dx.p;
      const float* bb = (const float*)db.p;
      float* by = (float*)dy.p;
      const long long bstride = (long long)brows * bcols;

      check(grxdnnSetCycleProbe(h, dslots, slots - 1) ==
                    GRXDNN_STATUS_SUCCESS &&
                grxdnnAddBiasBatchedForward(h, batch, brows, bcols, bx, bcols,
                                            bstride, bb, bcols, by, bcols,
                                            bstride) ==
                    GRXDNN_STATUS_INVALID_VALUE,
            "a probe one slot short is refused");
      check(grxdnnSetCycleProbe(h, dslots, slots) == GRXDNN_STATUS_SUCCESS &&
                grxdnnAddBiasBatchedForward(h, batch, brows, bcols, bx, bcols,
                                            bstride, bb, bcols, by, bcols,
                                            bstride) ==
                    GRXDNN_STATUS_SUCCESS,
            "a probe sized batch * per-launch slots runs");
      grxDeviceSynchronize();

      std::vector<grxCycleSlot> hs((size_t)slots);
      grxMemcpy(hs.data(), dslots, (size_t)slots * sizeof(grxCycleSlot),
                grxMemcpyDefault);
      grxCycleSummary s{};
      grxCycleSummarize(hs.data(), slots, &s);
      check(s.warps == slots, "every warp in the batched launch wrote a slot");

      grxdnnSetCycleProbe(h, nullptr, 0);
      grxFree(dslots);
    }
  }

  section("what it refuses");
  {
    float* f = (float*)dx.p;
    const float* fb = (const float*)db.p;
    check(grxdnnGeluForward(h, rows, cols, f, cols, (grxdnnGeluMode_t)7,
                            (float*)dy.p, cols) == GRXDNN_STATUS_INVALID_VALUE,
          "an unknown GELU mode is refused rather than defaulted");
    check(grxdnnGeluForward(h, 0, cols, f, cols, GRXDNN_GELU_EXACT,
                            (float*)dy.p, cols) == GRXDNN_STATUS_INVALID_VALUE,
          "zero rows are refused");
    check(grxdnnAddBiasForward(h, rows, cols, f, cols - 1, fb,
                               (float*)dy.p, cols) ==
              GRXDNN_STATUS_INVALID_VALUE,
          "a leading dimension smaller than the row is refused");
    check(grxdnnAddBiasForward(h, rows, cols, f, cols, nullptr,
                               (float*)dy.p, cols) ==
              GRXDNN_STATUS_INVALID_VALUE,
          "a null bias is refused");
    check(grxdnnAddBiasBatchedForward(h, 0, 2, 4, f, 4, 8, fb, 4,
                                      (float*)dy.p, 4, 8) ==
              GRXDNN_STATUS_INVALID_VALUE,
          "zero batch is refused");
    check(grxdnnAddBiasBatchedForward(h, 2, 2, 4, f, 4, -1, fb, 4,
                                      (float*)dy.p, 4, 8) ==
              GRXDNN_STATUS_INVALID_VALUE,
          "a negative input batch stride is refused");
    check(grxdnnAddBiasBatchedForward(h, 2, 2, 4, f, 4, 8, fb, -1,
                                      (float*)dy.p, 4, 8) ==
              GRXDNN_STATUS_INVALID_VALUE,
          "a negative bias batch stride is refused");
    check(grxdnnAddBiasBatchedForward(h, 2, 2, 4, f, 4, 8, fb, 4,
                                      (float*)dy.p, 4, -1) ==
              GRXDNN_STATUS_INVALID_VALUE,
          "a negative output batch stride is refused");
    check(grxdnnAddBiasBatchedForward(h, 2, 2, 4, f, 3, 8, fb, 4,
                                      (float*)dy.p, 4, 8) ==
              GRXDNN_STATUS_INVALID_VALUE,
          "a batched leading dimension smaller than the row is refused");
    check(grxdnnAddBiasBatchedForward(h, 2, 2, 4, f, 4, 8, nullptr, 4,
                                      (float*)dy.p, 4, 8) ==
              GRXDNN_STATUS_INVALID_VALUE,
          "a null batched bias is refused");
  }

  grxdnnDestroy(h);
  return grxtest::report();
}
