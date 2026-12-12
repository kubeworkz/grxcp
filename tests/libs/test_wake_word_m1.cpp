// M1 of the wake-word kit: a small int8 MLP on the PTA chiplet's digital twin.
//
// The plan (docs/designs/wake_word_kit.md) puts M1 on the PTA: two hidden
// layers and twelve outputs, fixed int8 weights resident on the tile, operands
// from the parent GPU's memory. This gate runs it and writes the evidence
// bundle E2 and E5: the accuracy against a CPU reference, the bitwise golden
// diff against the error model, and the analogGemm record of every GEMM.
//
// THE FIXTURE IS SYNTHETIC AND IS NOT SPEECH. Speech Commands v2 is not in this
// tree, so the frames come from tests/libs/wake_word_m1_fixture.py: twelve fixed
// patterns, 240 held out. The top-1 number below measures this pipeline on that
// fixture, not a wake word, and no line of the bundle says otherwise.
//
// THE ADC SHIFTS COME FROM THE TRAINING FRAMES. The fixture generator writes
// them beside the held-out file, and plan_shifts() reads only that file, so the
// held-out accuracy is not calibrated on itself. Both files go into the golden.
//
// THREE REFERENCES, AND EACH PINS SOMETHING THE OTHERS DO NOT.
//
//   float   the dequantised weights and activations in float32, no requantising
//   int8    the same rounded weights and codes, exact int32 sums on the CPU
//   model   pta_gemm() with the configuration read from grxDeviceProperty_t
//
// The device's sums must equal the model's bit for bit. The int8 reference is
// what the tile would give with its impairments off; the difference between it
// and the device is the analog error, and the difference between the float and
// int8 references is the quantisation's.
//
//   test_wake_word_m1 [128x64 | 256x64]      run and write the bundle
//   test_wake_word_m1 --quant [tile]         run the quantisers with no analog noise
//   test_wake_word_m1 --impair 0x?? [tile]   run with an explicit impairment mask
//   test_wake_word_m1 --seed 0x?? [tile]     run with an explicit error-model seed
//   test_wake_word_m1 --regenerate [tile]    write the golden from the model
//
// THE GOLDEN IS IN THE TREE. tests/libs/wake_word_m1_golden.txt is generated
// from the error model by --regenerate, never by hand and never from a device,
// so a clean checkout holds the gate with no --regenerate step.
//
// The bundle goes to build-mock/wake-word-m1, or -256x64 for the first tile.
// A model is not hardware: every number says it came from the twin.

#include <grx/grx.h>
#include <grx/grxblas.h>

#include "grx_test.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#ifdef GRXCP_ENABLE_PTA
#include "pta_twin_adapter.h"
#endif

using grxtest::check;
using grxtest::section;

#ifdef GRXCP_ENABLE_PTA
namespace {

#define M1_BITS_OF(a, w, adc, s) \
  ((uint32_t)(a) | ((uint32_t)(w) << 4) | ((uint32_t)(adc) << 8) | ((uint32_t)(s) << 12))

// The board plan's version 1 allowances, which tests/libs/test_grxblas_pta_chiplet
// also runs: six-bit activation and weight codes, a seven-bit ADC, thermal 1/4
// LSB, shot k 47/256, programming sigma 1 weight LSB, crosstalk 2%. Drift is
// off so the run is a function of the operands and the index.
const uint32_t kV1Impair = PTA_QUANT | PTA_THERMAL | PTA_SHOT | PTA_PROG_ERR | PTA_XTALK;
uint32_t g_impair = kV1Impair;
uint32_t g_seed = 0x2A;
const uint32_t kSigmaTh = 64, kSigmaSh = 47, kSigmaPr = 256, kXt = 5;

const char* impair_label() {
  static char text[40];
  if (g_impair == PTA_QUANT) return "quantizers only";
  if (g_impair == kV1Impair) return "v1 board allowances";
  std::snprintf(text, sizeof(text), "impairments 0x%02x", g_impair);
  return text;
}

struct Layer {
  int m = 0, k = 0;
  float w_scale = 0.0f, out_scale = 0.0f;
  std::vector<float> bias;
  std::vector<int8_t> w;      // m x k, row-major
  std::vector<int8_t> wcol;   // k x m, column-major A for grxBLAS and the tile
};

std::string source_dir() {
#ifdef GRXCP_SOURCE_DIR
  return GRXCP_SOURCE_DIR;
#else
  std::string f = __FILE__;
  const size_t slash = f.find_last_of("/\\");
  return std::filesystem::absolute(f.substr(0, slash) + "/../..").string();
#endif
}

bool read_model(const std::string& path, float* input_scale, std::vector<Layer>* layers) {
  std::ifstream in(path);
  if (!in) return false;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    std::string tag;
    is >> tag;
    if (tag == "shape") {
      int a = 0, b = 0, c = 0, d = 0;
      is >> a >> b >> c >> d;
      if (a != 40 || b != 64 || c != 32 || d != 12) return false;
      layers->resize(3);
    } else if (tag == "input_scale") {
      is >> *input_scale;
    } else if (tag.size() == 2 && tag[0] == 'l' && tag[1] >= '1' && tag[1] <= '3') {
      Layer& l = (*layers)[tag[1] - '1'];
      std::string what;
      is >> what;
      if (what == "m") {
        std::string eq;
        is >> l.m >> eq >> l.k >> eq >> l.w_scale >> eq >> l.out_scale;
      } else if (what == "bias") {
        l.bias.resize(l.m);
        for (float& v : l.bias) is >> v;
      } else if (what == "w") {
        for (int i = 0; i < l.k; ++i) {
          int v = 0;
          is >> v;
          l.w.push_back((int8_t)v);
        }
      }
    }
  }
  for (Layer& l : *layers) {
    if (l.m <= 0 || l.k <= 0 || (int)l.w.size() != l.m * l.k ||
        (int)l.bias.size() != l.m || l.w_scale <= 0.0f)
      return false;
    l.wcol.resize((size_t)l.k * l.m);
    for (int i = 0; i < l.m; ++i)
      for (int p = 0; p < l.k; ++p)
        l.wcol[(size_t)p * l.m + i] = l.w[(size_t)i * l.k + p];
  }
  return *input_scale > 0.0f && layers->size() == 3;
}

// want is "train" or "test": the file holds one set of frames under that tag,
// and any other frame-set tag ends the header. The SHA line is skipped.
bool read_frames(const std::string& path, const char* want, int* n, int* features,
                 int* classes, std::vector<int8_t>* x, std::vector<int>* y) {
  std::ifstream in(path);
  if (!in) return false;
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(in, line))
    if (!line.empty() && line[0] != '#') lines.push_back(line);
  size_t at = 0;
  bool found = false;
  for (; at < lines.size(); ++at) {
    std::istringstream is(lines[at]);
    std::string tag;
    is >> tag;
    if (tag == "train_sha256") continue;
    if (tag != want) {
      if (tag == "train" || tag == "test") break;
      continue;
    }
    std::string eq;
    is >> *n >> eq >> *features >> eq >> *classes;
    x->assign((size_t)*n * *features, 0);
    y->assign(*n, 0);
    found = true;
    ++at;
    while (at < lines.size()) {  // the held-out file has a hash line after the tag
      std::istringstream hs(lines[at]);
      std::string tag2;
      hs >> tag2;
      if (tag2 != "train_sha256") break;
      ++at;
    }
    break;
  }
  if (!found || *n <= 0) return false;
  for (int j = 0; j < *n; ++j, ++at) {
    if (at >= lines.size()) return false;
    std::istringstream is(lines[at]);
    is >> (*y)[j];
    for (int p = 0; p < *features; ++p) {
      int v = 0;
      is >> v;
      (*x)[(size_t)j * *features + p] = (int8_t)v;
    }
  }
  return true;
}

pta_cfg cfg_from_property(const grxAnalogGemm_t& p) {
  pta_cfg cfg;
  std::memset(&cfg, 0, sizeof(cfg));
  cfg.impair      = (uint32_t)p.impairments;
  cfg.act_bits    = (uint32_t)p.activationBits;
  cfg.w_bits      = (uint32_t)p.weightBits;
  cfg.adc_bits    = (uint32_t)p.adcBits;
  cfg.adc_shift   = (uint32_t)p.adcShift;
  cfg.seed        = pta_chiplet_gemm_seed((uint32_t)p.seed, (uint32_t)p.gemmIndex);
  cfg.sigma_th    = (uint32_t)p.thermalSigmaQ8;
  cfg.k_shot      = (uint32_t)p.shotCoefficientQ8;
  cfg.sigma_pr    = (uint32_t)p.programmingSigmaQ8;
  cfg.drift_sigma = (uint32_t)p.driftSigmaQ8;
  cfg.drift_log2  = (uint32_t)p.driftLog2Shots;
  cfg.drift_max   = (uint32_t)p.driftClampQ8;
  cfg.xtalk       = (uint32_t)p.crosstalkQ8;
  return cfg;
}

// The model's answer for one layer, in the buffer layout the device returns:
// C[i + j*m] is output i of frame j. pta_gemm walks the same shot order.
void model_layer(const pta_cfg& cfg, const pta_tile& tile, const Layer& l,
                 const std::vector<int8_t>& act, int n, std::vector<int32_t>* c) {
  pta_device dev;
  pta_device_init(&dev, &tile);
  pta_model_reset(&dev, cfg.seed);
  std::vector<int32_t> a((size_t)n * l.k), b(l.wcol.begin(), l.wcol.end());
  for (size_t i = 0; i < act.size(); ++i) a[i] = act[i];
  std::vector<int64_t> out((size_t)n * l.m);
  pta_gemm(&cfg, &tile, &dev, 0, n, l.m, l.k, a.data(), b.data(), out.data());
  pta_device_free(&dev);
  c->resize((size_t)n * l.m);
  for (size_t i = 0; i < out.size(); ++i)
    (*c)[i] = (int32_t)(uint32_t)(uint64_t)out[i];
}

struct Rig {
  int pta = -1, parent = -1;
  grxblasHandle_t h = nullptr;
};

grxAnalogGemm_t property(int device) {
  grxDeviceProp_t p{};
  grxGetDeviceProperties(&p, device);
  return p.analogGemm;
}

grxblasStatus_t device_layer(const Rig& rig, const Layer& l,
                             const std::vector<int8_t>& act, int n,
                             std::vector<int32_t>* c) {
  void *dA = nullptr, *dB = nullptr, *dC = nullptr;
  grxSetDevice(rig.parent);
  const size_t a_bytes = (size_t)l.k * l.m, b_bytes = (size_t)n * l.k;
  const size_t c_count = (size_t)n * l.m;
  if (grxMalloc(&dA, a_bytes) != grxSuccess || grxMalloc(&dB, b_bytes) != grxSuccess ||
      grxMalloc(&dC, c_count * sizeof(int32_t)) != grxSuccess)
    return GRXBLAS_STATUS_ALLOC_FAILED;
  grxMemcpy(dA, l.wcol.data(), a_bytes, grxMemcpyDefault);
  grxMemcpy(dB, act.data(), b_bytes, grxMemcpyDefault);
  std::vector<int32_t> zero(c_count, 0);
  grxMemcpy(dC, zero.data(), c_count * sizeof(int32_t), grxMemcpyDefault);

  grxSetDevice(rig.pta);
  const float one = 1.0f, fzero = 0.0f;
  const grxblasStatus_t s = grxblasGemmEx(
      rig.h, GRXBLAS_OP_N, GRXBLAS_OP_N, l.m, n, l.k, &one,
      dA, GRX_R_8I, l.m, dB, GRX_R_8I, l.k, &fzero, dC, GRX_R_32I, l.m);
  grxDeviceSynchronize();

  grxSetDevice(rig.parent);
  c->resize(c_count);
  grxMemcpy(c->data(), dC, c_count * sizeof(int32_t), grxMemcpyDeviceToHost);
  grxFree(dA);
  grxFree(dB);
  grxFree(dC);
  grxSetDevice(rig.pta);
  return s;
}

std::vector<int8_t> requant(const std::vector<int32_t>& c, const Layer& l, int n,
                            float in_scale) {
  std::vector<int8_t> out((size_t)n * l.m);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < l.m; ++i) {
      const float y = (float)c[(size_t)i + (size_t)j * l.m] * (l.w_scale * in_scale) +
                      l.bias[i];
      const float z = y > 0.0f ? y : 0.0f;
      long q = std::lroundf(z / l.out_scale);
      if (q < 0) q = 0;
      if (q > 127) q = 127;
      out[(size_t)j * l.m + i] = (int8_t)q;
    }
  return out;
}

std::vector<float> dequant(const std::vector<int32_t>& c, const Layer& l, int n,
                           float in_scale) {
  std::vector<float> out((size_t)n * l.m);
  for (size_t i = 0; i < c.size(); ++i)
    out[i] = (float)c[i] * (l.w_scale * in_scale) + l.bias[i % (size_t)l.m];
  return out;
}

int argmax_at(const std::vector<float>& z, int j, int m) {
  int best = 0;
  for (int i = 1; i < m; ++i)
    if (z[(size_t)j * m + i] > z[(size_t)j * m + best]) best = i;
  return best;
}

float accuracy(const std::vector<float>& logits, const std::vector<int>& y, int m) {
  int ok = 0;
  for (size_t j = 0; j < y.size(); ++j) ok += argmax_at(logits, (int)j, m) == y[j];
  return y.empty() ? 0.0f : 100.0f * (float)ok / (float)y.size();
}

struct Model {
  float input_scale = 0.0f;
  std::vector<Layer> layers;
};

std::vector<float> float_reference(const Model& model, const std::vector<int8_t>& x,
                                   int n, int features) {
  std::vector<float> a((size_t)n * features), b;
  for (size_t i = 0; i < x.size(); ++i) a[i] = (float)x[i] * model.input_scale;
  int k = features;
  for (size_t li = 0; li < model.layers.size(); ++li) {
    const Layer& l = model.layers[li];
    b.assign((size_t)n * l.m, 0.0f);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < l.m; ++i) {
        float sum = l.bias[i];
        for (int p = 0; p < k; ++p)
          sum += a[(size_t)j * k + p] * (l.w[(size_t)i * k + p] * l.w_scale);
        b[(size_t)j * l.m + i] = li + 1 == model.layers.size() ? sum : (sum > 0.0f ? sum : 0.0f);
      }
    a.swap(b);
    k = l.m;
  }
  return a;
}

// The ADC's shift is a choice per layer, not a property of the tile: the board
// plan's helper sizes it for a full K tile of full-range operands, and a layer
// of 40 inputs then puts its whole sum in five codes. The shift is set so the
// layer's largest 6-bit sum uses most of a 7-bit converter. The largest sum is
// taken over the TRAINING frames, never the held-out ones, so the held-out
// accuracy is not calibrated on its own inputs. The same numbers are computed
// here in --regenerate, so the golden and the run agree without a device.
uint32_t choose_shift(int64_t max_abs) {
  const int64_t codes = 63;  // 7-bit ADC, either way
  uint32_t s = 0;
  const int64_t want = max_abs + max_abs / 8;
  while (s < 40 && (codes << s) < want) ++s;
  return s;
}

std::vector<int32_t> sums6(const Layer& l, const std::vector<int8_t>& act, int n) {
  std::vector<int32_t> c((size_t)n * l.m, 0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < l.m; ++i) {
      int64_t sum = 0;
      for (int p = 0; p < l.k; ++p)
        sum += pta_quant(l.w[(size_t)i * l.k + p], 6, 8) *
               pta_quant(act[(size_t)j * l.k + p], 6, 8);
      c[(size_t)i + (size_t)j * l.m] = (int32_t)sum;
    }
  return c;
}

std::vector<uint32_t> plan_shifts(const Model& model, const std::vector<int8_t>& x, int n,
                                  int features) {
  std::vector<uint32_t> shifts(model.layers.size(), 0);
  std::vector<int8_t> act = x;
  float in_scale = model.input_scale;
  for (size_t li = 0; li < model.layers.size(); ++li) {
    const Layer& l = model.layers[li];
    const std::vector<int32_t> c = sums6(l, act, n);
    int64_t big = 0;
    for (int32_t v : c) big = std::llabs((long long)v) > big ? std::llabs((long long)v) : big;
    shifts[li] = choose_shift(big);
    if (li + 1 < model.layers.size()) {
      act = requant(c, l, n, in_scale);
      in_scale = l.out_scale;
    }
  }
  return shifts;
}

std::vector<int32_t> exact_layer(const Layer& l, const std::vector<int8_t>& act, int n) {
  std::vector<int32_t> c((size_t)n * l.m, 0);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < l.m; ++i) {
      int64_t sum = 0;
      for (int p = 0; p < l.k; ++p)
        sum += (int32_t)l.w[(size_t)i * l.k + p] * (int32_t)act[(size_t)j * l.k + p];
      c[(size_t)i + (size_t)j * l.m] = (int32_t)sum;
    }
  return c;
}

std::string join_path(const std::string& a, const std::string& b) {
  return (std::filesystem::path(a) / b).string();
}

void write_logits(const std::string& path, const std::vector<int32_t>& c, int n, int m,
                  const std::string& note) {
  std::ofstream out(path);
  out << "# wake-word M1 golden sums, model only; not a device output\n";
  out << "# " << note << "\n";
  out << "# j i sum of 12 classes, int32, frame-major\n";
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < m; ++i)
      out << j << " " << i << " " << c[(size_t)i + (size_t)j * m] << "\n";
}

bool read_logits(const std::string& path, std::vector<int32_t>* c) {
  std::ifstream in(path);
  if (!in) return false;
  std::string line;
  c->clear();
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    int j = 0, i = 0;
    long long v = 0;
    is >> j >> i >> v;
    c->push_back((int32_t)v);
  }
  return !c->empty();
}

int diff_logits(const std::vector<int32_t>& golden, const std::vector<int32_t>& device,
                const std::string& path, int n, int m) {
  int bad = 0;
  std::ofstream out(path);
  out << "# golden diff: wake_word_m1_golden.txt (model) against wake_word_m1_device.txt\n";
  if (golden.size() != device.size()) {
    out << "size differs: " << golden.size() << " against " << device.size() << "\n";
    return 1;
  }
  for (size_t k = 0; k < golden.size(); ++k)
    if (golden[k] != device[k]) {
      if (bad < 40) {
        const int j = (int)(k / (size_t)m), i = (int)(k % (size_t)m);
        out << "- " << j << " " << i << " " << golden[k] << "\n";
        out << "+ " << j << " " << i << " " << device[k] << "\n";
      }
      ++bad;
    }
  out << "# " << bad << " of " << golden.size() << " sums differ\n";
  (void)n;
  return bad;
}

}  // namespace
#endif  // GRXCP_ENABLE_PTA

int main(int argc, char** argv) {
#ifndef GRXCP_ENABLE_PTA
  (void)argc;
  (void)argv;
  std::printf("built without GRXCP_ENABLE_PTA; no PTA chiplet backend here. skipping\n");
  return 77;
#else
  pta_twin_build build;
  bool regenerate = false, quant_only = false, impair_given = false, seed_given = false;
  uint32_t impair_mask = 0;
  const char* tile_args[3] = {argv[0], nullptr, nullptr};
  int tile_argc = 1;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--regenerate") == 0)
      regenerate = true;
    else if (std::strcmp(argv[i], "--quant") == 0)
      quant_only = true;
    else if (std::strcmp(argv[i], "--impair") == 0 && i + 1 < argc) {
      impair_mask = (uint32_t)std::strtoul(argv[++i], nullptr, 16);
      impair_given = true;
    } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
      g_seed = (uint32_t)std::strtoul(argv[++i], nullptr, 16);
      seed_given = true;
    } else if (tile_argc < 3)
      tile_args[tile_argc++] = argv[i];
    else
      tile_argc = 4;
  }
  if (tile_argc > 3 || !grxtest::pta_twin_build_from_args(tile_argc, (char**)tile_args, &build))
    return 2;
  const pta_tile tile = {build.rows, build.cols, build.din_w, build.acc_w};
  if (quant_only) g_impair = PTA_QUANT;
  else if (impair_given) g_impair = impair_mask;

  const std::string src = source_dir();
  std::string bundle_name = build.rows == 128 ? "build-mock/wake-word-m1"
                                              : "build-mock/wake-word-m1-256x64";
  if (quant_only) bundle_name += "-quant";
  const std::string bundle = join_path(src, bundle_name);
  const std::string data_dir = join_path(src, "tests/libs");

  Model model;
  int n = 0, features = 0, classes = 0;
  std::vector<int8_t> x;
  std::vector<int> y;
  int tn = 0, tfeatures = 0, tclasses = 0;
  std::vector<int8_t> train_x;
  std::vector<int> train_y;
  if (!read_model(join_path(data_dir, "wake_word_m1_model.txt"), &model.input_scale,
                  &model.layers) ||
      !read_frames(join_path(data_dir, "wake_word_m1_fixture.txt"), "test", &n, &features,
                   &classes, &x, &y) ||
      !read_frames(join_path(data_dir, "wake_word_m1_train.txt"), "train", &tn, &tfeatures,
                   &tclasses, &train_x, &train_y)) {
    std::printf("FAIL: the M1 model, fixture or training frames do not read\n");
    return 1;
  }
  if (features != 40 || classes != 12 || model.layers.size() != 3 ||
      tfeatures != features || tclasses != classes || tn <= 0) {
    std::printf("FAIL: the model, the fixture and the training frames disagree\n");
    return 1;
  }
  std::filesystem::create_directories(bundle);
  const std::vector<uint32_t> shifts = plan_shifts(model, train_x, tn, features);

  char note[256];
  std::snprintf(note, sizeof(note),
                "tile %dx%d, int8 %d-%d-%d-%d, impairments 0x%02x, seed 0x%x",
                build.rows, build.cols, features, model.layers[0].m, model.layers[1].m,
                classes, g_impair, g_seed);

  if (regenerate) {
    std::vector<int8_t> act = x;
    std::vector<int32_t> c;
    float in_scale = model.input_scale;
    for (size_t li = 0; li < model.layers.size(); ++li) {
      pta_cfg cfg;
      std::memset(&cfg, 0, sizeof(cfg));
      cfg.impair = g_impair;
      cfg.act_bits = 6;
      cfg.w_bits = 6;
      cfg.adc_bits = 7;
      cfg.adc_shift = shifts[li];
      cfg.seed = pta_chiplet_gemm_seed(g_seed, (uint32_t)li);
      cfg.sigma_th = kSigmaTh;
      cfg.k_shot = kSigmaSh;
      cfg.sigma_pr = kSigmaPr;
      cfg.xtalk = kXt;
      model_layer(cfg, tile, model.layers[li], act, n, &c);
      if (li + 1 < model.layers.size()) {
        act = requant(c, model.layers[li], n, in_scale);
        in_scale = model.layers[li].out_scale;
      }
    }
    write_logits(join_path(data_dir, "wake_word_m1_golden.txt"), c, n, classes, note);
    std::printf("wrote %s from the error model, %d sums\n",
                join_path(data_dir, "wake_word_m1_golden.txt").c_str(), n * classes);
    return 0;
  }

  // BEFORE THE FIRST grx CALL: enumeration happens once, and the twin is the
  // only thing that puts a PTA device on a machine that has none.
  const bool installed = grxtest::pta_twin_install(build);
  section("M1 on the PTA chiplet's digital twin");
  check(installed, "the twin's window and link are installed");
  if (!installed) return grxtest::report();
  pta_twin* twin = grxtest::pta_twin_installed();

  int count = 0;
  GRX_REQUIRE(grxGetDeviceCount(&count), "grxGetDeviceCount");
  Rig rig;
  for (int i = 0; i < count; ++i) {
    grxDeviceProp_t p{};
    if (grxGetDeviceProperties(&p, i) == grxSuccess && p.deviceType == GRX_DEVICE_TYPE_PTA) {
      rig.pta = i;
      rig.parent = p.parentDevice;
      check(p.backend == GRX_BACKEND_MODEL, "it says it is a model, not hardware");
      break;
    }
  }
  check(rig.pta >= 0 && rig.parent >= 0, "a PTA device and its parent are enumerated");
  if (rig.pta < 0 || rig.parent < 0) return grxtest::report();
  GRX_REQUIRE(grxSetDevice(rig.pta), "grxSetDevice");
  if (grxblasCreate(&rig.h) != GRXBLAS_STATUS_SUCCESS) {
    check(false, "grxblasCreate");
    return grxtest::report();
  }

  pta_twin_write32(twin, PTA_TWIN_IMPAIR, g_impair);
  pta_twin_write32(twin, PTA_TWIN_BITS, M1_BITS_OF(6, 6, 7, shifts[0]));
  pta_twin_write32(twin, PTA_TWIN_SIGMA_TH, kSigmaTh);
  pta_twin_write32(twin, PTA_TWIN_SIGMA_SH, kSigmaSh);
  pta_twin_write32(twin, PTA_TWIN_SIGMA_PR, kSigmaPr);
  pta_twin_write32(twin, PTA_TWIN_XTALK, kXt);
  pta_twin_write32(twin, PTA_TWIN_DRIFT, 0);
  pta_twin_write32(twin, PTA_TWIN_DRIFT_MAX, 0);
  pta_twin_write32(twin, PTA_TWIN_SEED, g_seed);
  pta_twin_write32(twin, PTA_TWIN_CTRL, PTA_TWIN_CTRL_MODEL_RST);

  std::string analog_log;
  std::vector<int8_t> act = x;
  float in_scale = model.input_scale;
  std::vector<int32_t> model_final, device_final;
  int layer_bad = 0;
  uint32_t sat_total = 0;
  for (size_t li = 0; li < model.layers.size(); ++li) {
    const Layer& l = model.layers[li];
    pta_twin_write32(twin, PTA_TWIN_BITS, M1_BITS_OF(6, 6, 7, shifts[li]));
    const grxAnalogGemm_t p = property(rig.pta);
    char line[512];
    std::snprintf(line, sizeof(line),
                  "gemm %zu layer %zu shape %dx%dx%d tile %dx%d index %lld seed 0x%llx "
                  "impair 0x%llx bits %d/%d/%d shift %d thermal %d shot %d prog %d "
                  "xtalk %d drift %d/%d/%d analog %d calibration %d loopModes %d\n",
                  li, li + 1, l.m, n, l.k, p.tileRows, p.tileCols,
                  (long long)p.gemmIndex, (unsigned long long)p.seed,
                  (unsigned long long)p.impairments, p.activationBits, p.weightBits,
                  p.adcBits, p.adcShift, p.thermalSigmaQ8, p.shotCoefficientQ8,
                  p.programmingSigmaQ8, p.crosstalkQ8, p.driftSigmaQ8, p.driftLog2Shots,
                  p.driftClampQ8, p.gemmIsAnalogEmulated, p.calibrationValid, p.loopModes);
    analog_log += line;
    std::printf("  note  %s", line);

    check(p.tileIsPresent == 1 && p.gemmIsAnalogEmulated == 1,
          "the GEMM reports the analog tile");
    check(p.gemmIndex == (int64_t)li && p.seed == (int64_t)g_seed &&
              p.impairments == (int64_t)g_impair && p.adcShift == (int)shifts[li],
          "the property is the configuration this run programmed");
    check(p.calibrationValid == 0 && p.loopModes == 0,
          "no calibration trims and no loop mode are in force");

    std::vector<int32_t> want;
    model_layer(cfg_from_property(p), tile, l, act, n, &want);
    std::vector<int32_t> got;
    const grxblasStatus_t s = device_layer(rig, l, act, n, &got);
    const uint32_t sat = pta_twin_read32(twin, PTA_TWIN_SAT_CT);
    sat_total += sat;
    char sline[96];
    std::snprintf(sline, sizeof(sline), "saturations after gemm %zu: %u\n", li, sat);
    analog_log += sline;
    int bad = 0;
    if (s == GRXBLAS_STATUS_SUCCESS && got.size() == want.size()) {
      for (size_t i = 0; i < got.size(); ++i) bad += got[i] != want[i];
    } else {
      bad = (int)want.size();
    }
    layer_bad += bad;
    std::printf("  note  layer %zu: %d of %zu sums differ from the model, shift %u\n",
                li + 1, bad, want.size(), shifts[li]);
    check(s == GRXBLAS_STATUS_SUCCESS && bad == 0,
          "the device's sums are the error model's, bit for bit");

    if (li + 1 < model.layers.size()) {
      act = requant(got, l, n, in_scale);
      in_scale = l.out_scale;
    } else {
      device_final = got;
    }
  }

  std::vector<int32_t> golden;
  if (!read_logits(join_path(data_dir, "wake_word_m1_golden.txt"), &golden)) {
    std::printf("FAIL: %s is missing; run --regenerate first\n",
                join_path(data_dir, "wake_word_m1_golden.txt").c_str());
    return 1;
  }
  const int golden_bad = diff_logits(golden, device_final,
                                     join_path(bundle, "golden_diff.txt"), n, classes);
  std::printf("  note  golden file: %d of %zu sums differ from the model\n", golden_bad,
              golden.size());
  check(golden_bad == 0, "the device matches the golden generated from the model");

  // The CPU references: float32 with the dequantised weights, then the exact
  // int8 product with the same requantising the device path uses.
  const std::vector<float> f_logits = float_reference(model, x, n, features);
  std::vector<int8_t> act8 = x;
  float is = model.input_scale;
  std::vector<int32_t> exact;
  for (size_t li = 0; li < model.layers.size(); ++li) {
    exact = exact_layer(model.layers[li], act8, n);
    if (li + 1 < model.layers.size()) {
      act8 = requant(exact, model.layers[li], n, is);
      is = model.layers[li].out_scale;
    }
  }
  const std::vector<float> i_logits = dequant(exact, model.layers.back(), n, is);
  const std::vector<float> d_logits = dequant(device_final, model.layers.back(), n, is);
  const float fa = accuracy(f_logits, y, classes);
  const float ia = accuracy(i_logits, y, classes);
  const float da = accuracy(d_logits, y, classes);

  int agree_i = 0, agree_f = 0, elem_bad = 0;
  for (int j = 0; j < n; ++j) {
    const int pi = argmax_at(i_logits, j, classes);
    const int pd = argmax_at(d_logits, j, classes);
    const int pf = argmax_at(f_logits, j, classes);
    agree_i += pi == pd;
    agree_f += pf == pd;
  }
  for (size_t i = 0; i < exact.size(); ++i) elem_bad += exact[i] != device_final[i];

  char path[512];
  std::snprintf(path, sizeof(path), "%s/analog_gemm.log", bundle.c_str());
  std::ofstream(path) << analog_log;  // one line per GEMM, read before the call

  std::snprintf(path, sizeof(path), "%s/wake_word_m1_device.txt", bundle.c_str());
  write_logits(path, device_final, n, classes, "device sums through grxblasGemmEx");

  std::snprintf(path, sizeof(path), "%s/E2_accuracy.txt", bundle.c_str());
  {
    std::ofstream out(path);
    out << "wake-word M1 accuracy; SYNTHETIC FIXTURE, NOT SPEECH, NOT SPEECH COMMANDS\n";
    out << "device: PTA chiplet digital twin, " << build.rows << "x" << build.cols << ", "
                      << impair_label()
        << ", model not hardware\n";
    out << "fixture: 12 classes, " << n << " held out, 40 features (4 x 10 bands)\n";
    out << "float reference (dequantised weights, float32): " << fa << "%\n";
    out << "int8 CPU reference (exact sums): " << ia << "%\n";
    out << "PTA device: " << da << "%\n";
    out << "G1 (PTA within 1.0 point of float): " << (da + 1.0f >= fa ? "MET" : "NOT MET")
        << "\n";
    out << "PTA vs float reference: " << (100.0f * agree_f / n) << "% of decisions agree\n";
    out << "PTA vs int8 CPU reference: " << (100.0f * agree_i / n)
        << "% of decisions agree\n";
    out << "PTA against the exact int8 sums: " << elem_bad << " of " << exact.size()
        << " elements differ\n";
    for (int c = 0; c < classes; ++c) {
      int hit = 0, seen = 0;
      for (int j = 0; j < n; ++j)
        if (y[j] == c) {
          ++seen;
          hit += argmax_at(d_logits, j, classes) == c;
        }
      out << "class " << c << ": " << hit << "/" << seen << "\n";
    }
    out << "The accuracy gate is PTA within 1.0 point of the float reference; it is "
           "not a speech result.\n";
  }

  std::snprintf(path, sizeof(path), "%s/E5_pta.txt", bundle.c_str());
  {
    std::ofstream out(path);
    out << "wake-word M1 PTA report; model, not hardware\n";
    out << "tile: " << build.rows << "x" << build.cols << ", " << build.din_w << "-bit operands, "
        << build.acc_w << "-bit accumulator\n";
    out << "configuration: impair 0x" << std::hex << g_impair << std::dec << ", codes 6/6, "
        << "ADC 7 bits, shifts " << shifts[0] << "/" << shifts[1] << "/" << shifts[2]
        << " fitted on " << tn << " training frames, seed 0x" << std::hex << g_seed
        << std::dec << "\n";
    out << "calibration: calibrationValid 0 at all three GEMMs; no trims in force\n";
    out << "drift: PTA_DRIFT 0, so no drift over this run and no calibration interval\n";
    out << "GEMMs: 3, indices 0..2, every one reported analog; ADC saturations " << sat_total
        << "\n";
    out << "golden: " << layer_bad << " layer sums differ from the model\n";
    out << "golden file: " << golden_bad << " of " << golden.size() << " sums differ\n";
    out << "reference: pta_gemm(), built from grxDeviceProp_t.analogGemm and nothing else\n";
  }

  std::snprintf(path, sizeof(path), "%s/manifest.txt", bundle.c_str());
  {
    std::ofstream out(path);
    out << "command: test_wake_word_m1";
    if (regenerate) out << " --regenerate";
    if (quant_only) out << " --quant";
    if (impair_given) {
      char mask[16];
      std::snprintf(mask, sizeof(mask), "0x%02x", g_impair);
      out << " --impair " << mask;
    }
    if (seed_given) {
      char seed[16];
      std::snprintf(seed, sizeof(seed), "0x%02x", g_seed);
      out << " --seed " << seed;
    }
    out << " " << build.rows << "x" << build.cols << "\n";
    out << "tile: " << build.rows << "x" << build.cols << "\n";
    out << "device: PTA chiplet digital twin (GRX_BACKEND_MODEL)\n";
    out << "fixture: tests/libs/wake_word_m1_fixture.txt, " << n << " held out\n";
    out << "training frames: tests/libs/wake_word_m1_train.txt, " << tn
        << " frames, the input the ADC shifts are fitted on\n";
    out << "model: tests/libs/wake_word_m1_model.txt\n";
    out << "golden: tests/libs/wake_word_m1_golden.txt, from the model, " << n * classes
        << " sums\n";
    out << "bundle: " << bundle << "\n";
  }

  std::printf("  note  float %.2f%%, int8 %.2f%%, PTA %.2f%%; G1 accuracy %s on the synthetic fixture\n",
              fa, ia, da, da + 1.0f >= fa ? "MET" : "NOT MET");
  std::printf("  note  bundle: %s\n", bundle.c_str());
  check(grxblasDestroy(rig.h) == GRXBLAS_STATUS_SUCCESS, "grxblasDestroy");
  return grxtest::report();
#endif
}
