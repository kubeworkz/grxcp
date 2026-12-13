// M2 of the wake-word kit: the fp16 DS-CNN on the G100 TCU.
//
// The plan (docs/designs/wake_word_kit.md) puts M2 on the TCU. Standard and
// pointwise convolutions are im2col followed by grxblasGemmEx with fp16 A and
// B and an fp32 accumulator; depthwise convolutions are the kit's own SIMT
// kernel. It reads an fp32 copy of the fp16 boundary and fp32 copies of the
// fp16 weights, computes in fp32, and writes the fp16 boundary. The kit owns
// im2col and the rounding at every layer boundary.
//
// THE FIXTURE IS SYNTHETIC AND IS NOT SPEECH. Speech Commands v2 is not in this
// tree, so the frames come from tests/libs/wake_word_m2_fixture.py: twelve
// 49 x 10 patterns, 120 held out. The top-1 below measures this pipeline on
// that fixture, not a wake word, and no line of the bundle says otherwise.
//
// THREE REFERENCES. float is the model in fp32. fp16 is the same model with
// every layer boundary and every weight rounded to binary16 and an fp32
// accumulator, which is what the TCU path should approximate. The device is the
// TCU itself. G1 asks the device to stay within 1.0 point of the float head.
//
// THE 4 ULP BOUND IS A KERNEL BOUND. It compares the TCU with the fp16
// reference, which use the same fp16 weights and boundaries; only the order of
// the fp32 accumulation differs. The fp16 reference against fp32 is the model
// conversion error: it is reported, not gated at 4, because fp16 weight
// rounding alone moves these logits by most of that budget. G1 gates accuracy.
//
// THE HOST REFERENCE IS REPRODUCIBLE. Every product and sum is stored as a
// separate fp32 value, so FMA contraction cannot change a boundary; -O0, -O1,
// -O2 and -ffp-contract=off print the same fp16-vs-fp32 distance. The tier-2
// script builds --reference-only with and without contraction and compares them.
//
//   test_wake_word_m2 [--frames N] [--runs N] [--check-data] [--reference-only]
//                     [--dump-logits FILE] [module.vxbin]
//
// --reference-only computes the three host references and prints the fp16
// conversion and weights-only distances without a device module. It exists so
// the reference arithmetic can be checked and compared across builds.
//
// --frames measures the first N held-out frames instead of all 120; the bundle
// says the split is a subset and G1 is then NOT MEASURED on the fixed split.
// It exists because the full split takes many minutes on simx; one CTA per
// stage keeps the simulator's per-CTA charge down, and the work still scales
// with the frame count. --runs changes the latency sample count (default 20).
//
// --dump-logits writes one line per frame: the frame index, the true label, the
// TCU decision, and the 12 fp32 logits. Two backends can then be compared on the
// same frames and module without a second accuracy report.
//
// The module is tests/libs/wake_word_m2_kernels.vxbin, built by
// ci/build_kernel.sh --slot 1 (grxBLAS loads its own module at slot 0). The
// path may also come from WAKE_WORD_M2_MODULE. The bundle goes to
// build-real/wake-word-m2.
//
// LATENCY IS SIMX HOST WALL-CLOCK. This run is on the functional simulator, not
// the developer board, so the p50/p95/p99 below price the whole pipeline on
// this host and are not a G2 result. The board run is still owed.

#include <grx/grx.h>
#include <grx/grxblas.h>

#include "../common/fp16.h"
#include "../unit/grx_test.h"
#include "wake_word_m2_kernels.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using grxtest::check;
using grxtest::section;

namespace {

constexpr int kH = 49, kW = 10, kClasses = 12, kChannels = 64;
constexpr int kMaxFrames = 120;
constexpr int kConvH = 25, kConvW = 5;      // 5x5 stride 2, pad 2
constexpr int kPoolH = 12, kPoolW = 2;
constexpr int kPool2H = 6, kPool2W = 1;

float to_half(float v) { return grxtest::half_to_float(grxtest::float_to_half(v)); }

// Which halves of the fp16 model a reference call applies. The full fp16 model
// rounds both; kRoundWeights alone is the control that shows how much of the
// logit error is the weight conversion, with every activation left in fp32.
enum : int { kRoundActivations = 1, kRoundWeights = 2 };

std::string source_dir() {
#ifdef GRXCP_SOURCE_DIR
  return GRXCP_SOURCE_DIR;
#else
  std::string f = __FILE__;
  const size_t slash = f.find_last_of("/\\");
  return std::filesystem::absolute(f.substr(0, slash) + "/../..").string();
#endif
}

std::string join(const std::string& a, const std::string& b) {
  return (std::filesystem::path(a) / b).string();
}

struct Model {
  int h = 0, w = 0, classes = 0;
  std::vector<float> conv1_w, conv1_b;
  std::vector<float> dw1_w, dw1_b, pw1_w, pw1_b;
  std::vector<float> dw2_w, dw2_b, pw2_w, pw2_b;
  std::vector<float> dw3_w, dw3_b, pw3_w, pw3_b;
  std::vector<float> dense_w, dense_b;
  // Column-major copies for grxBLAS: A[m + k*M].
  std::vector<float> conv1_col, pw1_col, pw2_col, pw3_col, dense_col;
};

bool read_values(const std::string& line, size_t count, std::vector<float>* out) {
  std::istringstream is(line);
  out->assign(count, 0.0f);
  for (size_t i = 0; i < count; ++i)
    if (!(is >> (*out)[i])) return false;
  return true;
}

bool read_model(const std::string& path, Model* m) {
  std::ifstream in(path);
  if (!in) return false;
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line))
    if (!line.empty() && line[0] != '#') lines.push_back(line);
  bool have_input = false, have_classes = false;
  for (size_t at = 0; at < lines.size();) {
    std::istringstream is(lines[at]);
    std::string tag;
    is >> tag;
    ++at;
    if (tag == "input") {
      is >> m->h >> m->w;
      have_input = true;
    } else if (tag == "classes") {
      is >> m->classes;
      have_classes = true;
    } else if (tag == "conv1_w" || tag == "pw1_w" || tag == "pw2_w" ||
               tag == "pw3_w" || tag == "dense_w" || tag == "dw1_w" ||
               tag == "dw2_w" || tag == "dw3_w" || tag == "conv1_b" ||
               tag == "pw1_b" || tag == "pw2_b" || tag == "pw3_b" ||
               tag == "dense_b" || tag == "dw1_b" || tag == "dw2_b" ||
               tag == "dw3_b") {
      int rows = 0, cols = 0;
      is >> rows >> cols;
      std::vector<float>* dst = nullptr;
      if (tag == "conv1_w") dst = &m->conv1_w;
      else if (tag == "conv1_b") dst = &m->conv1_b;
      else if (tag == "dw1_w") dst = &m->dw1_w;
      else if (tag == "dw1_b") dst = &m->dw1_b;
      else if (tag == "pw1_w") dst = &m->pw1_w;
      else if (tag == "pw1_b") dst = &m->pw1_b;
      else if (tag == "dw2_w") dst = &m->dw2_w;
      else if (tag == "dw2_b") dst = &m->dw2_b;
      else if (tag == "pw2_w") dst = &m->pw2_w;
      else if (tag == "pw2_b") dst = &m->pw2_b;
      else if (tag == "dw3_w") dst = &m->dw3_w;
      else if (tag == "dw3_b") dst = &m->dw3_b;
      else if (tag == "pw3_w") dst = &m->pw3_w;
      else if (tag == "pw3_b") dst = &m->pw3_b;
      else if (tag == "dense_w") dst = &m->dense_w;
      else dst = &m->dense_b;
      if (rows <= 0 || cols <= 0 || at >= lines.size()) return false;
      if (!read_values(lines[at++], (size_t)rows * cols, dst)) return false;
      if ((int)dst->size() != rows * cols) return false;
    } else {
      return false;
    }
  }
  if (!have_input || !have_classes || m->h != kH || m->w != kW ||
      m->classes != kClasses)
    return false;
  auto size_ok = [](const std::vector<float>& v, size_t n) { return v.size() == n; };
  if (!size_ok(m->conv1_w, 64 * 25) || !size_ok(m->conv1_b, 64) ||
      !size_ok(m->dw1_w, 3 * 3 * 64) || !size_ok(m->dw1_b, 64) ||
      !size_ok(m->pw1_w, 64 * 64) || !size_ok(m->pw1_b, 64) ||
      !size_ok(m->dw2_w, 3 * 3 * 64) || !size_ok(m->dw2_b, 64) ||
      !size_ok(m->pw2_w, 64 * 64) || !size_ok(m->pw2_b, 64) ||
      !size_ok(m->dw3_w, 3 * 3 * 64) || !size_ok(m->dw3_b, 64) ||
      !size_ok(m->pw3_w, 64 * 64) || !size_ok(m->pw3_b, 64) ||
      !size_ok(m->dense_w, 12 * 64) || !size_ok(m->dense_b, 12))
    return false;
  auto cols = [](const std::vector<float>& w, int m, int k, std::vector<float>* out) {
    out->resize((size_t)m * k);
    for (int i = 0; i < m; ++i)
      for (int p = 0; p < k; ++p) (*out)[(size_t)p * m + i] = w[(size_t)i * k + p];
  };
  cols(m->conv1_w, 64, 25, &m->conv1_col);
  cols(m->pw1_w, 64, 64, &m->pw1_col);
  cols(m->pw2_w, 64, 64, &m->pw2_col);
  cols(m->pw3_w, 64, 64, &m->pw3_col);
  cols(m->dense_w, 12, 64, &m->dense_col);
  return true;
}

struct Frames {
  int n = 0, h = 0, w = 0, classes = 0;
  std::vector<float> x;
  std::vector<int> y;
  std::string train_sha;
};

bool read_frames(const std::string& path, const char* want, Frames* f,
                  bool require_rows = true) {
  std::ifstream in(path);
  if (!in) return false;
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line))
    if (!line.empty() && line[0] != '#') lines.push_back(line);
  if (lines.empty()) return false;
  std::istringstream head(lines[0]);
  std::string tag;
  head >> tag;
  if (tag != want) return false;
  std::string eq;
  head >> f->n >> eq >> f->h >> eq >> f->w >> eq >> f->classes;
  if (f->n <= 0 || f->h != kH || f->w != kW || f->classes != kClasses) return false;
  size_t at = 1;
  if (at < lines.size() && lines[at].rfind("train_sha256", 0) == 0) {
    std::istringstream hs(lines[at]);
    std::string k;
    hs >> k >> f->train_sha;
    ++at;
  }
  if (!require_rows) return true;
  f->x.assign((size_t)f->n * kH * kW, 0.0f);
  f->y.assign(f->n, 0);
  for (int i = 0; i < f->n; ++i, ++at) {
    if (at >= lines.size()) return false;
    std::istringstream is(lines[at]);
    is >> f->y[i];
    for (int p = 0; p < kH * kW; ++p)
      if (!(is >> f->x[(size_t)i * kH * kW + p])) return false;
  }
  return true;
}

int argmax_at(const std::vector<float>& z, int row, int m) {
  int best = 0;
  for (int i = 1; i < m; ++i)
    if (z[(size_t)row * m + i] > z[(size_t)row * m + best]) best = i;
  return best;
}

float accuracy(const std::vector<float>& logits, const std::vector<int>& y, int m) {
  int ok = 0;
  for (size_t j = 0; j < y.size(); ++j) ok += argmax_at(logits, (int)j, m) == y[j];
  return y.empty() ? 0.0f : 100.0f * (float)ok / (float)y.size();
}

struct LogitError {
  int max_at = 0;
  float max_abs = 0.0f, max_diff = 0.0f, weight_diff = 0.0f;
  float quantum = 0.0f, conversion_quanta = 0.0f, weight_quanta = 0.0f;
};

// One fp16 quantum at the largest logit magnitude in the batch. The three
// references share this measure so a reported number always means the same
// thing; the mode that prints it without a device is --reference-only.
LogitError logit_error(const std::vector<float>& f, const std::vector<float>& h,
                       const std::vector<float>& w) {
  LogitError e;
  for (size_t i = 0; i < f.size(); ++i) {
    e.max_abs = std::max(e.max_abs, std::fabs(f[i]));
    const float d = std::fabs(f[i] - h[i]);
    if (d > e.max_diff) {
      e.max_diff = d;
      e.max_at = (int)i;
    }
    e.weight_diff = std::max(e.weight_diff, std::fabs(f[i] - w[i]));
  }
  e.quantum =
      std::ldexp(1.0f, (int)std::floor(std::log2(std::max(e.max_abs, 1e-6f))) - 10);
  e.conversion_quanta = e.max_diff / e.quantum;
  e.weight_quanta = e.weight_diff / e.quantum;
  return e;
}

// ---- host references -------------------------------------------------------

// The reference must round the product and the sum separately, so two builds
// of the same source produce the same fp16 boundary flips. volatile stops the
// compiler contracting the pair into one fused multiply-add and reassociating
// the sum chain.
inline float mul_add(float a, float b, float c) {
  volatile float p = a * b;
  volatile float s = c + p;
  return s;
}

inline float add_ref(float a, float b) {
  volatile float s = a + b;
  return s;
}

void conv1_ref(const Frames& f, const Model& m, int round, std::vector<float>* out) {
  const bool half_a = (round & kRoundActivations) != 0;
  const bool half_w = (round & kRoundWeights) != 0;
  const int n = f.n, ohw = kConvH * kConvW, kdim = 25;
  std::vector<float> b((size_t)kdim * f.n * ohw);
  for (int fr = 0; fr < f.n; ++fr)
    for (int y = 0; y < kConvH; ++y)
      for (int x = 0; x < kConvW; ++x)
        for (int ky = 0; ky < 5; ++ky)
          for (int kx = 0; kx < 5; ++kx) {
            const int iy = y * 2 - 2 + ky, ix = x * 2 - 2 + kx;
            float v = 0.0f;
            if (iy >= 0 && iy < kH && ix >= 0 && ix < kW)
              v = f.x[((size_t)fr * kH + iy) * kW + ix];
            if (half_a) v = to_half(v);
            b[(size_t)(((size_t)fr * ohw + y * kConvW + x) * kdim) + (ky * 5 + kx)] = v;
          }
  out->assign((size_t)64 * f.n * ohw, 0.0f);
  for (int p = 0; p < f.n * ohw; ++p)
    for (int c = 0; c < 64; ++c) {
      float sum = m.conv1_b[c];
      for (int k = 0; k < kdim; ++k) {
        float w = m.conv1_col[(size_t)k * 64 + c];
        if (half_w) w = to_half(w);
        sum = mul_add(w, b[(size_t)p * kdim + k], sum);
      }
      const float v = sum > 0.0f ? sum : 0.0f;
      out->at((size_t)p * 64 + c) = half_a ? to_half(v) : v;
    }
  (void)n;
}

void dw_ref(const std::vector<float>& in, int n, int h, int w,
            const std::vector<float>& weight, const std::vector<float>& bias,
            int round, std::vector<float>* out) {
  const bool half_a = (round & kRoundActivations) != 0;
  const bool half_w = (round & kRoundWeights) != 0;
  out->assign(in.size(), 0.0f);
  for (int fr = 0; fr < n; ++fr)
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        for (int c = 0; c < 64; ++c) {
          float sum = bias[c];
          for (int ky = 0; ky < 3; ++ky) {
            const int iy = y - 1 + ky;
            if (iy < 0 || iy >= h) continue;
            for (int kx = 0; kx < 3; ++kx) {
              const int ix = x - 1 + kx;
              if (ix < 0 || ix >= w) continue;
              float v = in[(((size_t)fr * h + iy) * w + ix) * 64 + c];
              float k = weight[(size_t)(ky * 3 + kx) * 64 + c];
              if (half_a) v = to_half(v);
              if (half_w) k = to_half(k);
              sum = mul_add(v, k, sum);
            }
          }
          const float v = sum > 0.0f ? sum : 0.0f;
          out->at((((size_t)fr * h + y) * w + x) * 64 + c) =
              half_a ? to_half(v) : v;
        }
}

void pw_ref(const std::vector<float>& in, int n, int spatial,
            const std::vector<float>& wcol, const std::vector<float>& bias,
            int round, std::vector<float>* out) {
  const bool half_a = (round & kRoundActivations) != 0;
  const bool half_w = (round & kRoundWeights) != 0;
  out->assign((size_t)n * spatial * 64, 0.0f);
  for (int p = 0; p < n * spatial; ++p)
    for (int c = 0; c < 64; ++c) {
      float sum = bias[c];
      for (int k = 0; k < 64; ++k) {
        float w = wcol[(size_t)k * 64 + c];
        float v = in[(size_t)p * 64 + k];
        if (half_w) w = to_half(w);
        if (half_a) v = to_half(v);
        sum = mul_add(w, v, sum);
      }
      const float v = sum > 0.0f ? sum : 0.0f;
      out->at((size_t)p * 64 + c) = half_a ? to_half(v) : v;
    }
}

void pool_ref(const std::vector<float>& in, int n, int h, int w, bool round,
              std::vector<float>* out) {
  const int oh = h / 2, ow = w / 2;
  out->assign((size_t)n * oh * ow * 64, 0.0f);
  for (int fr = 0; fr < n; ++fr)
    for (int y = 0; y < oh; ++y)
      for (int x = 0; x < ow; ++x)
        for (int c = 0; c < 64; ++c) {
          float best = -1e30f;
          for (int dy = 0; dy < 2; ++dy)
            for (int dx = 0; dx < 2; ++dx)
              best = std::max(best, in[(((size_t)fr * h + y * 2 + dy) * w + x * 2 + dx) * 64 + c]);
          out->at((((size_t)fr * oh + y) * ow + x) * 64 + c) =
              round ? to_half(best) : best;
        }
}

void gap_ref(const std::vector<float>& in, int n, int h, int w, bool round,
             std::vector<float>* out) {
  out->assign((size_t)n * 64, 0.0f);
  for (int fr = 0; fr < n; ++fr)
    for (int c = 0; c < 64; ++c) {
      float sum = 0.0f;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
          sum = add_ref(sum, in[(((size_t)fr * h + y) * w + x) * 64 + c]);
      const float v = sum / (float)(h * w);
      out->at((size_t)fr * 64 + c) = round ? to_half(v) : v;
    }
}

void dense_ref(const std::vector<float>& f, int n, const Model& m, int round,
               std::vector<float>* out) {
  const bool half_a = (round & kRoundActivations) != 0;
  const bool half_w = (round & kRoundWeights) != 0;
  out->assign((size_t)n * 12, 0.0f);
  for (int j = 0; j < n; ++j)
    for (int c = 0; c < 12; ++c) {
      float sum = m.dense_b[c];
      for (int k = 0; k < 64; ++k) {
        float w = m.dense_col[(size_t)k * 12 + c];
        float v = f[(size_t)j * 64 + k];
        if (half_w) w = to_half(w);
        if (half_a) v = to_half(v);
        sum = mul_add(w, v, sum);
      }
      out->at((size_t)j * 12 + c) = sum;
    }
}

std::vector<float> forward_ref(const Frames& f, const Model& m, int round) {
  std::vector<float> a, b, c;
  const bool round_a = (round & kRoundActivations) != 0;
  conv1_ref(f, m, round, &a);
  dw_ref(a, f.n, kConvH, kConvW, m.dw1_w, m.dw1_b, round, &b);
  pw_ref(b, f.n, kConvH * kConvW, m.pw1_col, m.pw1_b, round, &a);
  pool_ref(a, f.n, kConvH, kConvW, round_a, &b);
  dw_ref(b, f.n, kPoolH, kPoolW, m.dw2_w, m.dw2_b, round, &a);
  pw_ref(a, f.n, kPoolH * kPoolW, m.pw2_col, m.pw2_b, round, &b);
  pool_ref(b, f.n, kPoolH, kPoolW, round_a, &a);
  dw_ref(a, f.n, kPool2H, kPool2W, m.dw3_w, m.dw3_b, round, &b);
  pw_ref(b, f.n, kPool2H * kPool2W, m.pw3_col, m.pw3_b, round, &a);
  gap_ref(a, f.n, kPool2H, kPool2W, round_a, &b);
  dense_ref(b, f.n, m, round, &c);
  return c;
}

}  // namespace

// ---- device ---------------------------------------------------------------

namespace {

struct Dev {
  grxblasHandle_t blas = nullptr;
  grxModule_t mod = nullptr;
  grxFunction_t im2col = nullptr, dw = nullptr, bias = nullptr, pool = nullptr;
  grxFunction_t gap = nullptr, bias32 = nullptr, probe = nullptr;
  unsigned block = 256;
};

bool get_fn(Dev* d, grxFunction_t* fn, const char* name) {
  if (grxModuleGetFunction(fn, d->mod, name) != grxSuccess) {
    std::printf("FAIL: the M2 module has no %s entry point\n", name);
    return false;
  }
  return true;
}

bool load_module(Dev* d, const char* path) {
  const grxError_t le = grxModuleLoad(&d->mod, path);
  if (le != grxSuccess) {
    std::printf("FAIL: cannot load %s: %s\n", path, grxGetErrorString(le));
    return false;
  }
  return get_fn(d, &d->im2col, "m2_im2col") && get_fn(d, &d->dw, "m2_dw") &&
         get_fn(d, &d->bias, "m2_bias") && get_fn(d, &d->pool, "m2_pool") &&
         get_fn(d, &d->gap, "m2_gap") && get_fn(d, &d->bias32, "m2_bias32") &&
         get_fn(d, &d->probe, "m2_probe");
}

bool launch(Dev* d, grxFunction_t fn, unsigned n, const void* args, size_t bytes) {
  // The kernels are grid-stride loops. Capping the grid is the difference
  // between 55,000 CTAs and about 4,000 on the 120-frame split, and simx
  // charges per CTA. On hardware the cap is visible as fewer, longer CTAs; the
  // element order and the arithmetic do not change.
  unsigned grid = (n + d->block - 1) / d->block;
  constexpr unsigned kMaxBlocks = 1;
  if (grid > kMaxBlocks) grid = kMaxBlocks;
  if (grxLaunchFunction(fn, dim3_t{grid, 1, 1}, dim3_t{d->block, 1, 1},
                        args, bytes, 0, nullptr) != grxSuccess) {
    std::printf("FAIL: launch: %s\n", grxGetErrorString(grxGetLastError()));
    return false;
  }
  return true;
}

struct Pipeline {
  Dev d;
  bool profile = false;
  int frames = 0;
  void *in = nullptr, *conv_b = nullptr, *conv_c = nullptr;
  void *a1 = nullptr, *a1f = nullptr, *dw1 = nullptr, *pw1_c = nullptr;
  void *a2 = nullptr, *a2f = nullptr, *p1 = nullptr, *p1f = nullptr;
  void *dw2 = nullptr, *pw2_c = nullptr, *a3 = nullptr, *a3f = nullptr;
  void *p2 = nullptr, *p2f = nullptr, *dw3 = nullptr, *pw3_c = nullptr;
  void *a4 = nullptr, *a4f = nullptr, *gapbuf = nullptr, *logits = nullptr;
  void *w_conv1 = nullptr, *w_dw1 = nullptr, *w_pw1 = nullptr;
  void *w_dw2 = nullptr, *w_pw2 = nullptr, *w_dw3 = nullptr, *w_pw3 = nullptr;
  void *w_dense = nullptr, *b_conv1 = nullptr, *b_dw1 = nullptr, *b_pw1 = nullptr;
  void *b_dw2 = nullptr, *b_pw2 = nullptr, *b_dw3 = nullptr, *b_pw3 = nullptr, *b_dense = nullptr;

  bool freed = false;
  ~Pipeline() { free_all(); }

  bool alloc(size_t n, void** p) {
    if (grxMalloc(p, n ? n : 1) != grxSuccess) {
      std::printf("FAIL: grxMalloc(%zu)\n", n);
      return false;
    }
    return true;
  }

  bool upload(const void* src, void* dst, size_t n) {
    return grxMemcpy(dst, src, n, grxMemcpyDefault) == grxSuccess;
  }

  bool upload_weights(const Model& m) {
    std::vector<uint16_t> h;
    auto up16 = [&](const std::vector<float>& src, int count, void* dst) {
      h.resize(count);
      for (int i = 0; i < count; ++i) h[i] = grxtest::float_to_half(src[i]);
      return upload(h.data(), dst, (size_t)count * 2);
    };
    auto up32 = [&](const std::vector<float>& src, int count, void* dst) {
      return upload(src.data(), dst, (size_t)count * 4);
    };
    // The depthwise kernels read fp32. The values uploaded are the fp16-rounded
    // weights converted back to fp32, so this is a representation change, not a
    // precision change.
    auto up32h = [&](const std::vector<float>& src, int count, void* dst) {
      std::vector<float> f(count);
      for (int i = 0; i < count; ++i) f[i] = to_half(src[i]);
      return upload(f.data(), dst, (size_t)count * 4);
    };
    return up16(m.conv1_col, 64 * 25, w_conv1) && up32(m.conv1_b, 64, b_conv1) &&
           up32h(m.dw1_w, 3 * 3 * 64, w_dw1) && up32(m.dw1_b, 64, b_dw1) &&
           up16(m.pw1_col, 64 * 64, w_pw1) && up32(m.pw1_b, 64, b_pw1) &&
           up32h(m.dw2_w, 3 * 3 * 64, w_dw2) && up32(m.dw2_b, 64, b_dw2) &&
           up16(m.pw2_col, 64 * 64, w_pw2) && up32(m.pw2_b, 64, b_pw2) &&
           up32h(m.dw3_w, 3 * 3 * 64, w_dw3) && up32(m.dw3_b, 64, b_dw3) &&
           up16(m.pw3_col, 64 * 64, w_pw3) && up32(m.pw3_b, 64, b_pw3) &&
           up16(m.dense_col, 12 * 64, w_dense) && up32(m.dense_b, 12, b_dense);
  }

  bool prepare(const Model& m, int n) {
    frames = n;
    const size_t in_n = (size_t)n * kH * kW;
    const size_t conv_n = (size_t)n * kConvH * kConvW;
    const size_t c_n = 64 * conv_n;
    const size_t p1_n = (size_t)n * kPoolH * kPoolW * 64;
    const size_t p2_n = (size_t)n * kPool2H * kPool2W * 64;
    return alloc(in_n * 2, &in) && alloc(25 * conv_n * 2, &conv_b) &&
           alloc(c_n * 4, &conv_c) && alloc(c_n * 2, &a1) && alloc(c_n * 4, &a1f) &&
           alloc(c_n * 2, &dw1) && alloc(c_n * 4, &pw1_c) &&
           alloc(c_n * 2, &a2) && alloc(c_n * 4, &a2f) &&
           alloc(p1_n * 2, &p1) && alloc(p1_n * 4, &p1f) &&
           alloc(p1_n * 2, &dw2) && alloc((size_t)n * kPoolH * kPoolW * 64 * 4, &pw2_c) &&
           alloc(p1_n * 2, &a3) && alloc(p1_n * 4, &a3f) &&
           alloc(p2_n * 2, &p2) && alloc(p2_n * 4, &p2f) &&
           alloc(p2_n * 2, &dw3) && alloc(p2_n * 4, &pw3_c) &&
           alloc(p2_n * 2, &a4) && alloc(p2_n * 4, &a4f) &&
           alloc((size_t)n * 64 * 2, &gapbuf) && alloc((size_t)n * 12 * 4, &logits) &&
           alloc(64 * 25 * 2, &w_conv1) && alloc(64 * 4, &b_conv1) &&
           alloc(3 * 3 * 64 * 4, &w_dw1) && alloc(64 * 4, &b_dw1) &&
           alloc(64 * 64 * 2, &w_pw1) && alloc(64 * 4, &b_pw1) &&
           alloc(3 * 3 * 64 * 4, &w_dw2) && alloc(64 * 4, &b_dw2) &&
           alloc(64 * 64 * 2, &w_pw2) && alloc(64 * 4, &b_pw2) &&
           alloc(3 * 3 * 64 * 4, &w_dw3) && alloc(64 * 4, &b_dw3) &&
           alloc(64 * 64 * 2, &w_pw3) && alloc(64 * 4, &b_pw3) &&
           alloc(12 * 64 * 2, &w_dense) && alloc(12 * 4, &b_dense) &&
           upload_weights(m);
  }

  bool gemm(int m, int n, int k, void* A, int lda, void* B, int ldb, void* C, int ldc) {
    const float one = 1.0f, zero = 0.0f;
    const grxblasStatus_t s = grxblasGemmEx(
        d.blas, GRXBLAS_OP_N, GRXBLAS_OP_N, m, n, k, &one, A, GRX_R_16F, lda,
        B, GRX_R_16F, ldb, &zero, C, GRX_R_32F, ldc);
    if (s == GRXBLAS_STATUS_NOT_SUPPORTED || s == GRXBLAS_STATUS_ARCH_MISMATCH) {
      std::printf("wake-word: M2 requires the G100 TCU fp16 path; grxblasGemmEx "
                  "returned %s. Refusing.\n", grxblasGetStatusString(s));
      std::exit(2);
    }
    if (s != GRXBLAS_STATUS_SUCCESS) {
      std::printf("FAIL: grxblasGemmEx(%d,%d,%d): %s\n", m, n, k,
                  grxblasGetStatusString(s));
      return false;
    }
    return true;
  }

  bool run(const std::vector<uint16_t>& input, std::vector<float>* out) {
    auto last = std::chrono::steady_clock::now();
    auto mark = [&](const char* name) {
      if (!profile) return true;
      if (grxDeviceSynchronize() != grxSuccess) return false;
      const auto now = std::chrono::steady_clock::now();
      std::fprintf(stderr, "  time %-14s %9.1f ms\n", name,
                   std::chrono::duration<float, std::milli>(now - last).count());
      last = now;
      return true;
    };
    if (!upload(input.data(), in, input.size() * 2)) return false;
    m2_im2col_args ic{};
    ic.in = (uint64_t)(uintptr_t)in;
    ic.out = (uint64_t)(uintptr_t)conv_b;
    ic.frames = (uint32_t)frames;
    ic.c = 1; ic.h = kH; ic.w = kW; ic.kh = 5; ic.kw = 5;
    ic.stride = 2; ic.pad = 2; ic.oh = kConvH; ic.ow = kConvW;
    if (!launch(&d, d.im2col, (unsigned)((size_t)frames * kConvH * kConvW * 25), &ic, sizeof(ic)))
      return false;
    std::fprintf(stderr, "  stage im2col\n");
    if (!mark("im2col")) return false;

    const int conv_n = frames * kConvH * kConvW;
    if (!gemm(64, conv_n, 25, w_conv1, 64, conv_b, 25, conv_c, 64)) return false;
    std::fprintf(stderr, "  stage conv1 gemm\n");
    if (!mark("conv1 gemm")) return false;

    m2_bias_args bc{};
    bc.in = (uint64_t)(uintptr_t)conv_c; bc.bias = (uint64_t)(uintptr_t)b_conv1;
    bc.out = (uint64_t)(uintptr_t)a1; bc.out32 = (uint64_t)(uintptr_t)a1f;
    bc.m = 64; bc.n = (uint32_t)conv_n; bc.relu = 1;
    if (!launch(&d, d.bias, 64u * (unsigned)conv_n, &bc, sizeof(bc))) return false;

    m2_dw_args d1{};
    d1.in = (uint64_t)(uintptr_t)a1f; d1.weight = (uint64_t)(uintptr_t)w_dw1;
    d1.bias = (uint64_t)(uintptr_t)b_dw1; d1.out = (uint64_t)(uintptr_t)dw1;
    d1.frames = (uint32_t)frames; d1.h = kConvH; d1.w = kConvW; d1.c = 64;
    if (!launch(&d, d.dw, (unsigned)((size_t)frames * kConvH * kConvW * 64), &d1, sizeof(d1)))
      return false;
    std::fprintf(stderr, "  stage dw1 + bias\n");
    if (!mark("bias1+dw1")) return false;

    if (!gemm(64, conv_n, 64, w_pw1, 64, dw1, 64, pw1_c, 64)) return false;
    std::fprintf(stderr, "  stage pw1 gemm\n");
    if (!mark("pw1 gemm")) return false;
    bc.in = (uint64_t)(uintptr_t)pw1_c; bc.bias = (uint64_t)(uintptr_t)b_pw1;
    bc.out = (uint64_t)(uintptr_t)a2; bc.out32 = (uint64_t)(uintptr_t)a2f;
    bc.m = 64; bc.n = (uint32_t)conv_n; bc.relu = 1;
    if (!launch(&d, d.bias, 64u * (unsigned)conv_n, &bc, sizeof(bc))) return false;

    m2_pool_args p1a{};
    p1a.in = (uint64_t)(uintptr_t)a2f; p1a.out = (uint64_t)(uintptr_t)p1;
    p1a.out32 = (uint64_t)(uintptr_t)p1f;
    p1a.frames = (uint32_t)frames; p1a.h = kConvH; p1a.w = kConvW; p1a.c = 64;
    if (!launch(&d, d.pool, (unsigned)((size_t)frames * kPoolH * kPoolW * 64), &p1a, sizeof(p1a)))
      return false;
    std::fprintf(stderr, "  stage pool1\n");
    if (!mark("bias2+pool1")) return false;

    d1.in = (uint64_t)(uintptr_t)p1f; d1.weight = (uint64_t)(uintptr_t)w_dw2;
    d1.bias = (uint64_t)(uintptr_t)b_dw2; d1.out = (uint64_t)(uintptr_t)dw2;
    d1.h = kPoolH; d1.w = kPoolW;
    if (!launch(&d, d.dw, (unsigned)((size_t)frames * kPoolH * kPoolW * 64), &d1, sizeof(d1)))
      return false;

    const int p1_n = frames * kPoolH * kPoolW;
    if (!gemm(64, p1_n, 64, w_pw2, 64, dw2, 64, pw2_c, 64)) return false;
    std::fprintf(stderr, "  stage dw2 + pw2\n");
    if (!mark("dw2+pw2")) return false;
    bc.in = (uint64_t)(uintptr_t)pw2_c; bc.bias = (uint64_t)(uintptr_t)b_pw2;
    bc.out = (uint64_t)(uintptr_t)a3; bc.out32 = (uint64_t)(uintptr_t)a3f;
    bc.m = 64; bc.n = (uint32_t)p1_n; bc.relu = 1;
    if (!launch(&d, d.bias, 64u * (unsigned)p1_n, &bc, sizeof(bc))) return false;

    m2_pool_args p2a{};
    p2a.in = (uint64_t)(uintptr_t)a3f; p2a.out = (uint64_t)(uintptr_t)p2;
    p2a.out32 = (uint64_t)(uintptr_t)p2f;
    p2a.frames = (uint32_t)frames; p2a.h = kPoolH; p2a.w = kPoolW; p2a.c = 64;
    if (!launch(&d, d.pool, (unsigned)((size_t)frames * kPool2H * kPool2W * 64), &p2a, sizeof(p2a)))
      return false;
    std::fprintf(stderr, "  stage pool2\n");
    if (!mark("bias3+pool2")) return false;

    d1.in = (uint64_t)(uintptr_t)p2f; d1.weight = (uint64_t)(uintptr_t)w_dw3;
    d1.bias = (uint64_t)(uintptr_t)b_dw3; d1.out = (uint64_t)(uintptr_t)dw3;
    d1.h = kPool2H; d1.w = kPool2W;
    if (!launch(&d, d.dw, (unsigned)((size_t)frames * kPool2H * kPool2W * 64), &d1, sizeof(d1)))
      return false;

    const int p2_n = frames * kPool2H * kPool2W;
    if (!gemm(64, p2_n, 64, w_pw3, 64, dw3, 64, pw3_c, 64)) return false;
    std::fprintf(stderr, "  stage dw3 + pw3\n");
    if (!mark("dw3+pw3")) return false;
    bc.in = (uint64_t)(uintptr_t)pw3_c; bc.bias = (uint64_t)(uintptr_t)b_pw3;
    bc.out = (uint64_t)(uintptr_t)a4; bc.out32 = (uint64_t)(uintptr_t)a4f;
    bc.m = 64; bc.n = (uint32_t)p2_n; bc.relu = 1;
    if (!launch(&d, d.bias, 64u * (unsigned)p2_n, &bc, sizeof(bc))) return false;

    m2_gap_args ga{};
    ga.in = (uint64_t)(uintptr_t)a4f; ga.out = (uint64_t)(uintptr_t)gapbuf;
    ga.frames = (uint32_t)frames; ga.h = kPool2H; ga.w = kPool2W; ga.c = 64;
    if (!launch(&d, d.gap, (unsigned)(frames * 64), &ga, sizeof(ga))) return false;

    if (!gemm(12, frames, 64, w_dense, 12, gapbuf, 64, logits, 12)) return false;

    m2_bias32_args b32{};
    b32.in = (uint64_t)(uintptr_t)logits; b32.bias = (uint64_t)(uintptr_t)b_dense;
    b32.m = 12; b32.n = (uint32_t)frames;
    if (!launch(&d, d.bias32, (unsigned)(12 * frames), &b32, sizeof(b32))) return false;

    if (!mark("gap+dense")) return false;
    if (grxDeviceSynchronize() != grxSuccess) return false;
    std::fprintf(stderr, "  stage sync\n");
    out->assign((size_t)frames * 12, 0.0f);
    return grxMemcpy(out->data(), logits, out->size() * 4, grxMemcpyDefault) == grxSuccess;
  }

  void free_all() {
    if (freed) return;
    freed = true;
    void* all[] = {in, conv_b, conv_c, a1, a1f, dw1, pw1_c, a2, a2f, p1, p1f,
                   dw2, pw2_c, a3, a3f, p2, p2f, dw3, pw3_c, a4, a4f, gapbuf, logits,
                   w_conv1, w_dw1, w_pw1, w_dw2, w_pw2, w_dw3, w_pw3, w_dense,
                   b_conv1, b_dw1, b_pw1, b_dw2, b_pw2, b_dw3, b_pw3, b_dense};
    for (void* p : all)
      if (p) grxFree(p);
    in = conv_b = conv_c = a1 = a1f = dw1 = pw1_c = a2 = a2f = p1 = p1f = dw2 =
        pw2_c = a3 = a3f = p2 = p2f = dw3 = pw3_c = a4 = a4f = gapbuf = logits =
            w_conv1 = w_dw1 = w_pw1 = w_dw2 = w_pw2 = w_dw3 = w_pw3 = w_dense =
                b_conv1 = b_dw1 = b_pw1 = b_dw2 = b_pw2 = b_dw3 = b_pw3 = b_dense =
                    nullptr;
  }
};

float pct(std::vector<float> v, float q) {
  if (v.empty()) return 0.0f;
  std::sort(v.begin(), v.end());
  size_t at = (size_t)std::ceil(q * (float)v.size()) - 1;
  if (at >= v.size()) at = v.size() - 1;
  return v[at];
}

}  // namespace

int main(int argc, char** argv) {
  const std::string src = source_dir();
  const std::string data_dir = join(src, "tests/libs");
  const std::string bundle = join(src, "build-real/wake-word-m2");

  const char* module = nullptr;
  const char* dump_logits = nullptr;
  int frame_arg = 0, run_arg = 0;
  bool profile = false, check_data = false, reference_only = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc)
      frame_arg = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--runs") == 0 && i + 1 < argc)
      run_arg = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--profile") == 0)
      profile = true;
    else if (std::strcmp(argv[i], "--check-data") == 0)
      check_data = true;
    else if (std::strcmp(argv[i], "--reference-only") == 0)
      reference_only = true;
    else if (std::strcmp(argv[i], "--dump-logits") == 0) {
      if (i + 1 >= argc) {
        std::printf("FAIL: --dump-logits needs a path\n");
        return 1;
      }
      dump_logits = argv[++i];
    }
    else if (!module)
      module = argv[i];
  }

  Model model;
  Frames train, test;
  if (!read_model(join(data_dir, "wake_word_m2_model.txt"), &model) ||
      !read_frames(join(data_dir, "wake_word_m2_train_manifest.txt"), "train", &train,
                   false) ||
      !read_frames(join(data_dir, "wake_word_m2_fixture.txt"), "test", &test)) {
    std::printf("FAIL: the M2 model, fixture or training manifest do not read\n");
    return 1;
  }
  if (train.n != 480) {
    std::printf("FAIL: the training manifest has %d frames, expected 480\n", train.n);
    return 1;
  }
  if (train.train_sha.empty() || train.train_sha != test.train_sha) {
    std::printf("FAIL: the training manifest and fixture hashes differ\n");
    return 1;
  }
  if (check_data) {
    std::printf("data ok: train %d frames, test %d frames, hash %s\n", train.n,
                test.n, test.train_sha.c_str());
    return 0;
  }
  if (test.n > kMaxFrames) {
    std::printf("FAIL: the fixture has %d frames, the gate is built for %d\n",
                test.n, kMaxFrames);
    return 1;
  }
  const int frames = frame_arg > 0 ? frame_arg : test.n;
  if (frames <= 0 || frames > test.n) {
    std::printf("FAIL: --frames %d is outside 1..%d\n", frames, test.n);
    return 1;
  }
  const bool full_split = frames == test.n;
  Frames data = test;
  data.n = frames;
  data.x.resize((size_t)frames * kH * kW);
  data.y.resize(frames);

  std::fprintf(stderr, "  reference: float\n");
  std::vector<float> f_logits = forward_ref(data, model, 0);
  std::fprintf(stderr, "  reference: fp16\n");
  std::vector<float> h_logits =
      forward_ref(data, model, kRoundActivations | kRoundWeights);
  std::vector<float> w_logits = forward_ref(data, model, kRoundWeights);
  if (reference_only) {
    const LogitError e = logit_error(f_logits, h_logits, w_logits);
    std::printf("reference-only: fp16 vs fp32 max |diff| %g = %.5f fp16 quanta at %g; "
                "weights-only max |diff| %g = %.5f fp16 quanta; max at frame %d class %d\n",
                e.max_diff, e.conversion_quanta, e.max_abs, e.weight_diff,
                e.weight_quanta, e.max_at / kClasses, e.max_at % kClasses);
    return 0;
  }
  const float fa = accuracy(f_logits, data.y, kClasses);
  const float ha = accuracy(h_logits, data.y, kClasses);

  if (!module) module = std::getenv("WAKE_WORD_M2_MODULE");
  if (!module || !*module) {
    std::printf("SKIPPED: no M2 kernel module; pass wake_word_m2_kernels.vxbin "
                "or set WAKE_WORD_M2_MODULE\n");
    return 77;
  }
  if (!std::filesystem::exists(module)) {
    std::printf("SKIPPED: %s does not exist; build it with ci/build_kernel.sh --slot 1\n",
                module);
    return 77;
  }

  int count = 0;
  if (grxGetDeviceCount(&count) != grxSuccess || count <= 0) {
    std::printf("SKIPPED: no device\n");
    return 77;
  }
  if (grxSetDevice(0) != grxSuccess) return 1;
  grxDeviceProp_t prop{};
  grxGetDeviceProperties(&prop, 0);

  Dev dev;
  dev.block = (unsigned)(prop.maxThreadsPerBlock > 0 ? prop.maxThreadsPerBlock : 64);
  if (dev.block > 256) dev.block = 256;
  if (grxblasCreate(&dev.blas) != GRXBLAS_STATUS_SUCCESS) {
    std::printf("FAIL: grxblasCreate\n");
    return 1;
  }

  section("M2 fp16 DS-CNN on the G100 TCU");
  unsigned types = 0;
  const grxblasStatus_t ts = grxblasGetTensorTypes(dev.blas, &types);
  if (ts != GRXBLAS_STATUS_SUCCESS || (types & GRXBLAS_TENSOR_FP16) == 0) {
    std::printf("wake-word: M2 requires the G100 TCU fp16 path; this device "
                "reports no fp16 tensor type. Refusing.\n");
    grxblasDestroy(dev.blas);
    return 2;
  }
  check(true, "the device reports an fp16 tensor type");
  if (!load_module(&dev, module)) {
    grxblasDestroy(dev.blas);
    return grxtest::report();
  }
  check(true, "the M2 kernels load and expose every entry point");

  // The conversion helpers the depthwise kernel uses are the kit's, so gate them
  // against the host mirror rather than trusting that both round the same way.
  {
    std::vector<float> in = {0.0f, 1.0f, -1.0f, 0.1f, 1.0f / 3.0f, 65504.0f,
                             0.00006103515625f, -0.0f, 1234.5f};
    std::vector<float> got(in.size(), 0.0f);
    void *di = nullptr, *do_ = nullptr;
    if (grxMalloc(&di, in.size() * 4) == grxSuccess &&
        grxMalloc(&do_, in.size() * 4) == grxSuccess &&
        grxMemcpy(di, in.data(), in.size() * 4, grxMemcpyDefault) == grxSuccess) {
      m2_probe_args pa{};
      pa.in = (uint64_t)(uintptr_t)di; pa.out = (uint64_t)(uintptr_t)do_;
      pa.n = (uint32_t)in.size();
      const bool ok = launch(&dev, dev.probe, (unsigned)in.size(), &pa, sizeof(pa)) &&
                      grxDeviceSynchronize() == grxSuccess &&
                      grxMemcpy(got.data(), do_, in.size() * 4, grxMemcpyDefault) == grxSuccess;
      int bad = 0;
      for (size_t i = 0; i < in.size(); ++i)
        if (!ok || got[i] != to_half(in[i])) ++bad;
      check(ok && bad == 0, "the device's fp16 conversion matches the host's");
      if (bad)
        std::printf("  note  %d of %zu conversions differ\n", bad, in.size());
      grxFree(di);
      grxFree(do_);
    } else {
      check(false, "the conversion probe could allocate");
    }
  }

  std::vector<uint16_t> input(data.x.size());
  for (size_t i = 0; i < data.x.size(); ++i)
    input[i] = grxtest::float_to_half(data.x[i]);

  Pipeline pipe;
  pipe.d = dev;
  pipe.profile = profile;
  if (!pipe.prepare(model, frames)) {
    grxModuleUnload(dev.mod);
    grxblasDestroy(dev.blas);
    return grxtest::report();
  }
  std::vector<float> d_logits;
  if (!pipe.run(input, &d_logits)) {
    grxModuleUnload(dev.mod);
    grxblasDestroy(dev.blas);
    return grxtest::report();
  }
  const float da = accuracy(d_logits, data.y, kClasses);
  const int correct = (int)std::lround(da * frames / 100.0f);
  if (full_split) {
    check(da + 1.0f >= fa, "G1: the TCU is within 1.0 point of the float head");
  } else {
    std::printf("  note  %d-frame subset: G1 is not measured on the fixed %d-frame split\n",
                frames, test.n);
  }

  // The 4 ULP bound is a KERNEL bound, not an end-to-end fp16-vs-fp32 bound.
  // One ULP here is one step of the fp16 significand at the largest logit
  // magnitude in the batch (2^-10 at 1.34), because the model's storage is
  // binary16. The TCU and the fp16 reference use the same fp16 weights and the
  // same boundary rule; only the order of the fp32 accumulation can differ.
  // That is the comparison the 4 ULP bound can hold, and the one the kit's G1
  // wording names ("M2's fp16 GEMMs stay inside the ULP bound").
  //
  // The fp16 reference against fp32 is model-conversion error. It is reported,
  // not gated at 4. The weights-only control below is the evidence: rounding
  // the weights alone (no activation boundary) already moves these logits by
  // most of the 4-quanta budget, and the GAP round then feeds a dense head
  // whose weights are large. A 4-quanta end-to-end conversion bound has no
  // derivation; G1 gates the accuracy.
  const LogitError err = logit_error(f_logits, h_logits, w_logits);
  const float max_abs = err.max_abs, max_diff = err.max_diff, weight_diff = err.weight_diff;
  const float quantum = err.quantum;
  const float conversion_quanta = err.conversion_quanta;
  const float weight_quanta = err.weight_quanta;
  std::printf("  note  fp16 reference vs fp32: max |diff| %g = %.2f fp16 quanta at %g "
              "(conversion error; reported, not gated)\n",
              max_diff, conversion_quanta, max_abs);
  std::printf("  note  fp16 weights, fp32 boundaries: max |diff| %g = %.2f fp16 quanta\n",
              weight_diff, weight_quanta);

  float tcu_diff = 0.0f;
  for (size_t i = 0; i < h_logits.size(); ++i)
    tcu_diff = std::max(tcu_diff, std::fabs(d_logits[i] - h_logits[i]));
  const float tcu_quanta = tcu_diff / quantum;
  std::printf("  note  TCU vs fp16 reference: max |diff| %g = %.2f fp16 quanta at %g\n",
              tcu_diff, tcu_quanta, max_abs);
  if (full_split) {
    check(tcu_quanta <= 4.0f,
          "the TCU is within 4 ULP of the fp16 reference at the logits");
  } else {
    std::printf("  note  %d-frame subset: the 4 ULP bound is stated for the fixed split\n",
                frames);
  }

  // Write the accuracy before the latency runs: a slow or interrupted
  // simulator run must still leave the measured accuracy on disk.
  std::filesystem::create_directories(bundle);
  {
    std::ofstream out(join(bundle, "E2_accuracy.txt"));
    out << "wake-word M2 accuracy; SYNTHETIC FIXTURE, NOT SPEECH, NOT SPEECH COMMANDS\n";
    out << "device: " << prop.name << " (GRX-G100 TCU, VORTEX_DRIVER="
        << (std::getenv("VORTEX_DRIVER") ? std::getenv("VORTEX_DRIVER") : "?") << ")\n";
    out << "simx model: " << prop.multiProcessorCount << " core(s), maxThreadsPerBlock "
        << prop.maxThreadsPerBlock << ", warpSize " << prop.warpSize << "\n";
    out << "split: " << frames << " of " << test.n << " held-out frames"
        << (full_split ? " (the fixed split)" : " (a subset; G1 is not measured on the fixed split)") << "\n";
    out << "float reference (fp32): " << fa << "%\n";
    out << "fp16 CPU reference: " << ha << "%\n";
    out << "G100 TCU: " << da << "% (" << correct << "/" << frames << ")\n";
    out << "G1: " << (full_split ? (da + 1.0f >= fa ? "MET" : "NOT MET")
                                  : "NOT MEASURED on this subset") << "\n";
  }

  // Written with E2, before the latency runs, so an interrupted run keeps it.
  if (dump_logits) {
    std::ofstream out(dump_logits);
    if (!out) {
      std::printf("FAIL: cannot write %s\n", dump_logits);
      grxModuleUnload(dev.mod);
      grxblasDestroy(dev.blas);
      return 1;
    }
    out << "# wake-word M2 logits; SYNTHETIC FIXTURE, NOT SPEECH\n";
    out << "# device: " << prop.name << "; driver: "
        << (std::getenv("VORTEX_DRIVER") ? std::getenv("VORTEX_DRIVER") : "?")
        << "\n";
    out << "# split: " << frames << " of " << test.n << " held-out frames\n";
    out << "# frame label pred c0 c1 c2 c3 c4 c5 c6 c7 c8 c9 c10 c11\n";
    out.precision(9);
    for (int j = 0; j < frames; ++j) {
      out << j << " " << data.y[j] << " " << argmax_at(d_logits, j, kClasses);
      for (int c = 0; c < kClasses; ++c)
        out << " " << d_logits[(size_t)j * kClasses + c];
      out << "\n";
    }
    if (!out) {
      std::printf("FAIL: cannot write %s\n", dump_logits);
      grxModuleUnload(dev.mod);
      grxblasDestroy(dev.blas);
      return 1;
    }
    std::printf("  note  logits: %s (%d frames)\n", dump_logits, frames);
  }

  // Latency, batch one, on the simulator. Warmup is not timed.
  const int warmup = 3;
  const int runs = run_arg > 0 ? run_arg : 20;
  std::vector<uint16_t> one(input.begin(), input.begin() + kH * kW);
  std::vector<float> one_logits;
  std::vector<float> ms;
  Pipeline lat;
  lat.d = dev;
  if (!lat.prepare(model, 1)) {
    grxModuleUnload(dev.mod);
    grxblasDestroy(dev.blas);
    return grxtest::report();
  }
  for (int i = 0; i < warmup; ++i)
    if (!lat.run(one, &one_logits)) break;
  for (int i = 0; i < runs; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!lat.run(one, &one_logits)) break;
    const auto t1 = std::chrono::steady_clock::now();
    ms.push_back(std::chrono::duration<float, std::milli>(t1 - t0).count());
  }
  check((int)ms.size() == runs, "all latency runs completed");
  const float p50 = pct(ms, 0.50f), p95 = pct(ms, 0.95f), p99 = pct(ms, 0.99f);
  float mean = 0.0f;
  for (float v : ms) mean += v;
  mean = ms.empty() ? 0.0f : mean / (float)ms.size();

  int agree_f = 0, agree_h = 0;
  for (int j = 0; j < frames; ++j) {
    agree_f += argmax_at(f_logits, j, kClasses) == argmax_at(d_logits, j, kClasses);
    agree_h += argmax_at(h_logits, j, kClasses) == argmax_at(d_logits, j, kClasses);
  }

  {
    std::ofstream out(join(bundle, "E2_accuracy.txt"));
    out << "wake-word M2 accuracy; SYNTHETIC FIXTURE, NOT SPEECH, NOT SPEECH COMMANDS\n";
    out << "device: " << prop.name << " (GRX-G100 TCU, VORTEX_DRIVER="
        << (std::getenv("VORTEX_DRIVER") ? std::getenv("VORTEX_DRIVER") : "?") << ")\n";
    out << "simx model: " << prop.multiProcessorCount << " core(s), maxThreadsPerBlock "
        << prop.maxThreadsPerBlock << ", warpSize " << prop.warpSize << "\n";
    out << "split: " << frames << " of " << test.n << " held-out frames"
        << (full_split ? "" : " (a subset; G1 is not measured on the fixed split)") << "\n";
    out << "train: " << train.n << " frames; dense head fitted on their global-average features\n";
    out << "train hash: " << test.train_sha << "\n";
    out << "float reference (fp32): " << fa << "%\n";
    out << "fp16 CPU reference (fp16 boundaries, fp32 accumulate): " << ha << "%\n";
    out << "G100 TCU (fp16 GemmEx + SIMT depthwise): " << da << "% (" << correct
        << "/" << frames << ")\n";
    out << "G1 (TCU within 1.0 point of float): " << (full_split ?
        (da + 1.0f >= fa ? "MET" : "NOT MET") : "NOT MEASURED on this subset") << "\n";
    out << "TCU vs float decisions: " << (100.0f * agree_f / frames) << "% agree\n";
    out << "TCU vs fp16 decisions: " << (100.0f * agree_h / frames) << "% agree\n";
    out << "fp16 reference vs fp32: max |diff| " << max_diff << " = "
        << conversion_quanta << " fp16 quanta at " << max_abs
        << " (model conversion; not a 4-quanta gate)\n";
    out << "fp16 weights, fp32 boundaries: max |diff| " << weight_diff << " = "
        << weight_quanta << " fp16 quanta\n";
    out << "TCU vs fp16 reference: max |diff| " << tcu_diff << " = "
        << tcu_quanta << " fp16 quanta; 4-quanta bound "
        << (full_split ? (tcu_quanta <= 4.0f ? "MET" : "NOT MET")
                       : "NOT MEASURED on this subset")
        << "\n";
    out << "per class (TCU):\n";
    for (int c = 0; c < kClasses; ++c) {
      int hit = 0, seen = 0;
      for (int j = 0; j < frames; ++j)
        if (data.y[j] == c) {
          ++seen;
          hit += argmax_at(d_logits, j, kClasses) == c;
        }
      out << "class " << c << ": " << hit << "/" << seen << "\n";
    }
    out << "confusion (true -> predicted):\n";
    for (int t = 0; t < kClasses; ++t) {
      int row[kClasses] = {0};
      for (int j = 0; j < frames; ++j)
        if (data.y[j] == t) ++row[argmax_at(d_logits, j, kClasses)];
      out << "true " << t << ":";
      for (int p = 0; p < kClasses; ++p) out << " " << row[p];
      out << "\n";
    }
    out << "false accepts per hour: NOT MEASURED, the synthetic fixture has no negative set\n";
    out << "The accuracy gate is TCU within 1.0 point of the float head; it is not a "
           "speech result.\n";
  }

  {
    std::ofstream out(join(bundle, "E3_latency.txt"));
    out << "wake-word M2 latency; SIMX HOST WALL-CLOCK, NOT THE DEVELOPER BOARD\n";
    out << "device: " << prop.name << ", VORTEX_DRIVER="
        << (std::getenv("VORTEX_DRIVER") ? std::getenv("VORTEX_DRIVER") : "?") << "\n";
    out << "simx model: " << prop.multiProcessorCount << " core(s), maxThreadsPerBlock "
        << prop.maxThreadsPerBlock << ", warpSize " << prop.warpSize << "\n";
    out << "batch: 1; warmup " << warmup << "; measured " << runs << "\n";
    out << "p50 " << p50 << " ms; p95 " << p95 << " ms; p99 " << p99 << " ms; mean "
        << mean << " ms\n";
    out << "G2 (p95 <= the hop period on the developer board): NOT MEASURED; simx "
           "has no board clock and the hop is not fixed in a model card yet\n";
    out << "device cycles and a grx-prof trace: NOT CAPTURED on simx\n";
  }

  {
    std::ofstream out(join(bundle, "manifest.txt"));
    out << "command: test_wake_word_m2 " << module << "\n";
    out << "device: " << prop.name << "\n";
    out << "simx model: " << prop.multiProcessorCount << " core(s), maxThreadsPerBlock "
        << prop.maxThreadsPerBlock << ", warpSize " << prop.warpSize << "\n";
    out << "driver: " << (std::getenv("VORTEX_DRIVER") ? std::getenv("VORTEX_DRIVER") : "?") << "\n";
    out << "sysroot: " << (std::getenv("VORTEX_PATH") ? std::getenv("VORTEX_PATH") : "?") << "\n";
    out << "module: " << module << "\n";
    out << "fixture: tests/libs/wake_word_m2_fixture.txt, " << test.n << " held out; "
        << frames << " measured\n";
    out << "train: tests/libs/wake_word_m2_train_manifest.txt, " << train.n
        << " frames (generated from seed 11; not stored)\n";
    out << "latency runs: " << runs << "\n";
    out << "model: tests/libs/wake_word_m2_model.txt\n";
    out << "bundle: " << bundle << "\n";
  }

  std::printf("  note  float %.2f%%, fp16 %.2f%%, TCU %.2f%% (%d/%d); G1 %s\n",
              fa, ha, da, correct, frames,
              full_split ? (da + 1.0f >= fa ? "MET" : "NOT MET") : "not measured on a subset");
  std::printf("  note  latency on simx, batch 1: p50 %.1f ms, p95 %.1f ms, p99 %.1f ms\n",
              p50, p95, p99);
  std::printf("  note  bundle: %s\n", bundle.c_str());

  lat.free_all();
  pipe.free_all();
  grxModuleUnload(dev.mod);
  grxblasDestroy(dev.blas);
  return grxtest::report();
}
