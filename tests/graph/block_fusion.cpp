// Small graph-ingestion and fusion prototype for the transformer block.
//
// The block is described once as a small POD graph of tensor nodes. The same
// graph runs through existing grxBLAS and grxDNN primitives (the unfused path),
// and a fusion pass rewrites it into a second graph (the fused path):
//
//   * runs of per-head AddBias nodes become one batched AddBias launch,
//   * an AddBias followed by GELU becomes one fused bias+GELU launch,
//   * causal attention's mask+softmax pair becomes one fused kernel launch.
//
// Full-block correctness is checked both against the PyTorch reference in
// block_ref.bin and bit for bit against the unfused block at every observable
// stage, and launch count and per-launch MCYCLE spans are measured for both
// graphs on simx. On rtlsim the gate runs a bounded fusion micrograph that
// checks all three fused kernels bitwise against the unfused primitives and
// measures their launch spans; a full 20-plus-launch block takes many minutes
// per replay on RTL. As in block_cycles, the absolute launch preamble is
// reported only when calibration shows MCYCLE restarts at each launch (simx);
// spans are valid on both backends.

#include <grx/grx.h>
#include <grx/grxblas.h>
#include <grx/grxdnn.h>
#include <grx/grx_cycles.h>

#include "grx_graph.h"
#include "block_fusion_abi.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kMagic = 0x4B4C4247u;   // 'GBLK'
constexpr uint32_t kVersion = 1u;
constexpr float kEps = 1e-5f;
constexpr int kMaxProbeRegions = 64;
constexpr int kCalibN = 4;

int failures = 0;
int g_mcycle_resets = -1;
uint64_t g_calib[kCalibN] = {0, 0, 0, 0};

void expect(bool ok, const char* what) {
  std::printf("  %s  %s\n", ok ? "ok  " : "FAIL", what);
  if (!ok) ++failures;
}

struct Case {
  uint32_t seq = 0, dim = 0, heads = 0, ff = 0, causal = 0;
  std::vector<float> x;
  std::vector<float> g1, b1, g2, b2;
  std::vector<float> Wq, Wk, Wv, bq, bk, bv, Wo, bo, W1, bf1, W2, bf2;
  std::vector<float> h1, q, k, v, a, p, x2, h2, f1, act, f2, y;
};

bool rd(std::FILE* f, std::vector<float>* v, size_t n) {
  v->resize(n);
  return std::fread(v->data(), sizeof(float), n, f) == n;
}

bool load_ref(const char* path, std::vector<Case>* out) {
  std::FILE* f = std::fopen(path, "rb");
  if (!f) return false;
  auto u32 = [&](uint32_t* x) { return std::fread(x, sizeof(*x), 1, f) == 1; };
  uint32_t magic = 0, version = 0, count = 0;
  if (!u32(&magic) || !u32(&version) || !u32(&count) || magic != kMagic ||
      version != kVersion || count == 0) {
    std::fclose(f);
    return false;
  }
  bool ok = true;
  for (uint32_t i = 0; i < count && ok; ++i) {
    Case c{};
    ok = u32(&c.seq) && u32(&c.dim) && u32(&c.heads) && u32(&c.ff) &&
         u32(&c.causal);
    if (!ok) break;
    const size_t S = c.seq, D = c.dim, F = c.ff;
    ok = ok && rd(f, &c.x, S * D) &&
         rd(f, &c.g1, D) && rd(f, &c.b1, D) && rd(f, &c.g2, D) &&
         rd(f, &c.b2, D) &&
         rd(f, &c.Wq, D * D) && rd(f, &c.Wk, D * D) && rd(f, &c.Wv, D * D) &&
         rd(f, &c.bq, D) && rd(f, &c.bk, D) && rd(f, &c.bv, D) &&
         rd(f, &c.Wo, D * D) && rd(f, &c.bo, D) &&
         rd(f, &c.W1, D * F) && rd(f, &c.bf1, F) &&
         rd(f, &c.W2, F * D) && rd(f, &c.bf2, D) &&
         rd(f, &c.h1, S * D) &&
         rd(f, &c.q, S * D) && rd(f, &c.k, S * D) && rd(f, &c.v, S * D) &&
         rd(f, &c.a, S * D) &&
         rd(f, &c.p, S * D) && rd(f, &c.x2, S * D) && rd(f, &c.h2, S * D) &&
         rd(f, &c.f1, S * F) && rd(f, &c.act, S * F) && rd(f, &c.f2, S * D) &&
         rd(f, &c.y, S * D);
    if (ok) out->push_back(std::move(c));
  }
  std::fclose(f);
  return ok && !out->empty();
}

struct Buffer {
  void* p = nullptr;
  size_t bytes = 0;
  explicit Buffer(size_t b) : bytes(b) {
    if (b && grxMalloc(&p, b) != grxSuccess) p = nullptr;
  }
  ~Buffer() { if (p) grxFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  float* f() const { return (float*)p; }
};

enum class TensorId : int {
  X, G1, B1, G2, B2, Wq, Wk, Wv, Bq, Bk, Bv, Wo, Bo, W1, Bf1, W2, Bf2,
  H1, Q, K, V, A, P, X2, H2, F1, Act, F2, Y, Ws, Count
};

size_t attention_ws(const Case& c) {
  size_t bytes = 0;
  grxdnnAttentionWorkspaceSize(1, (int)c.heads, (int)c.seq,
                               (int)c.dim / (int)c.heads, &bytes);
  return bytes;
}

struct Buffers {
  std::vector<Buffer*> t;

  explicit Buffers(const Case& c) : t((size_t)TensorId::Count, nullptr) {
    auto up = [&](TensorId id, const std::vector<float>& v) {
      Buffer* b = new Buffer(v.size() * sizeof(float));
      if (b->p) grxMemcpy(b->p, v.data(), v.size() * sizeof(float),
                          grxMemcpyDefault);
      t[(size_t)id] = b;
    };
    auto alloc = [&](TensorId id, size_t bytes) {
      t[(size_t)id] = new Buffer(bytes);
    };
    up(TensorId::X, c.x);
    up(TensorId::G1, c.g1); up(TensorId::B1, c.b1);
    up(TensorId::G2, c.g2); up(TensorId::B2, c.b2);
    up(TensorId::Wq, c.Wq); up(TensorId::Wk, c.Wk); up(TensorId::Wv, c.Wv);
    up(TensorId::Bq, c.bq); up(TensorId::Bk, c.bk); up(TensorId::Bv, c.bv);
    up(TensorId::Wo, c.Wo); up(TensorId::Bo, c.bo);
    up(TensorId::W1, c.W1); up(TensorId::Bf1, c.bf1);
    up(TensorId::W2, c.W2); up(TensorId::Bf2, c.bf2);

    const size_t S = c.seq, D = c.dim, F = c.ff;
    const size_t sd = S * D * sizeof(float);
    const size_t sf = S * F * sizeof(float);
    alloc(TensorId::H1, sd);
    alloc(TensorId::Q, sd); alloc(TensorId::K, sd); alloc(TensorId::V, sd);
    alloc(TensorId::A, sd); alloc(TensorId::P, sd); alloc(TensorId::X2, sd);
    alloc(TensorId::H2, sd);
    alloc(TensorId::F1, sf); alloc(TensorId::Act, sf);
    alloc(TensorId::F2, sd); alloc(TensorId::Y, sd);
    alloc(TensorId::Ws, attention_ws(c));
  }

  ~Buffers() {
    for (Buffer* b : t) delete b;
  }
  Buffers(const Buffers&) = delete;
  Buffers& operator=(const Buffers&) = delete;

  bool valid() const {
    for (Buffer* b : t)
      if (!b || !b->p) return false;
    return true;
  }
  void* ptr(TensorId id) const { return t[(size_t)id]->p; }
  float* f(TensorId id) const { return (float*)ptr(id); }
  size_t elems(TensorId id) const { return t[(size_t)id]->bytes / sizeof(float); }
};

const float* cp_f(const Buffers& b, TensorId id, long long off = 0) {
  return reinterpret_cast<const float*>(b.ptr(id)) + off;
}

float* fp(const Buffers& b, TensorId id, long long off = 0) {
  return reinterpret_cast<float*>(b.ptr(id)) + off;
}

enum class OpKind {
  LayerNorm,
  Gemm,
  GemmStrided,
  Attention,
  AddBias,
  AddBiasBatched,
  Gelu,
  GeluBias,
  CausalSoftmax,
  Copy,
  Saxpy
};

struct Node {
  OpKind kind = OpKind::LayerNorm;
  TensorId in = TensorId::Count;
  TensorId in2 = TensorId::Count;
  TensorId in3 = TensorId::Count;
  TensorId out = TensorId::Count;
  TensorId aux = TensorId::Count;
  long long in_off = 0, in2_off = 0, in3_off = 0, out_off = 0, aux_off = 0;

  int rows = 0, cols = 0, ldx = 0, ldy = 0;
  int m = 0, n = 0, k = 0, batch = 1;
  int transa = 0, transb = 0;
  int lda = 0, ldb = 0, ldc = 0;
  long long strideA = 0, strideB = 0, strideC = 0;
  float alpha = 0.0f, beta = 0.0f, eps = 0.0f;
  int mode = 0;
  int seq = 0, heads = 0, head_dim = 0;
  int copy_bytes = 0;
};

struct Graph {
  std::vector<Node> nodes;
};

struct FusionStats {
  int batched_groups = 0;
  int batched_from = 0;
  int batched_to = 0;
  int bias_gelu = 0;
  int mask_softmax = 0;
};

Graph build_block_graph(const Case& c) {
  const int S = (int)c.seq, D = (int)c.dim, H = (int)c.heads;
  const int F = (int)c.ff, Dh = D / H;
  const float one = 1.0f, zero = 0.0f;
  Graph g;

  Node ln{};
  ln.kind = OpKind::LayerNorm;
  ln.in = TensorId::X; ln.in2 = TensorId::G1; ln.in3 = TensorId::B1;
  ln.out = TensorId::H1;
  ln.rows = S; ln.cols = D; ln.ldx = D; ln.ldy = D; ln.eps = kEps;
  g.nodes.push_back(ln);

  struct Proj { TensorId w, bias, out; };
  const Proj projs[3] = {
      {TensorId::Wq, TensorId::Bq, TensorId::Q},
      {TensorId::Wk, TensorId::Bk, TensorId::K},
      {TensorId::Wv, TensorId::Bv, TensorId::V},
  };
  for (const Proj& pr : projs) {
    Node gemm{};
    gemm.kind = OpKind::GemmStrided;
    gemm.in = pr.w; gemm.in2 = TensorId::H1; gemm.out = pr.out;
    gemm.m = Dh; gemm.n = S; gemm.k = D;
    gemm.transa = 0; gemm.transb = 0;
    gemm.lda = D; gemm.ldb = D; gemm.ldc = Dh;
    gemm.alpha = one; gemm.beta = zero;
    gemm.batch = H;
    gemm.strideA = Dh; gemm.strideB = 0; gemm.strideC = (long long)S * Dh;
    g.nodes.push_back(gemm);

    for (int hh = 0; hh < H; ++hh) {
      Node bias{};
      bias.kind = OpKind::AddBias;
      bias.in = pr.out; bias.in2 = pr.bias; bias.out = pr.out;
      bias.in_off = bias.out_off = (long long)hh * S * Dh;
      bias.in2_off = (long long)hh * Dh;
      bias.rows = S; bias.cols = Dh; bias.ldx = Dh; bias.ldy = Dh;
      g.nodes.push_back(bias);
    }
  }

  Node attn{};
  attn.kind = OpKind::Attention;
  attn.in = TensorId::Q; attn.in2 = TensorId::K; attn.in3 = TensorId::V;
  attn.out = TensorId::A; attn.aux = TensorId::Ws;
  attn.seq = S; attn.heads = H; attn.head_dim = Dh;
  attn.mode = c.causal ? 1 : 0;
  g.nodes.push_back(attn);

  for (int hh = 0; hh < H; ++hh) {
    Node gemm{};
    gemm.kind = OpKind::Gemm;
    gemm.in = TensorId::Wo; gemm.in_off = (long long)hh * Dh * D;
    gemm.in2 = TensorId::A; gemm.in2_off = (long long)hh * S * Dh;
    gemm.out = TensorId::P;
    gemm.m = D; gemm.n = S; gemm.k = Dh;
    gemm.transa = 0; gemm.transb = 0;
    gemm.lda = D; gemm.ldb = Dh; gemm.ldc = D;
    gemm.alpha = one; gemm.beta = (hh == 0) ? zero : one;
    g.nodes.push_back(gemm);
  }

  Node pbias{};
  pbias.kind = OpKind::AddBias;
  pbias.in = TensorId::P; pbias.in2 = TensorId::Bo; pbias.out = TensorId::P;
  pbias.rows = S; pbias.cols = D; pbias.ldx = D; pbias.ldy = D;
  g.nodes.push_back(pbias);

  Node copy1{};
  copy1.kind = OpKind::Copy;
  copy1.in = TensorId::P; copy1.out = TensorId::X2;
  copy1.copy_bytes = (int)((size_t)S * D * sizeof(float));
  g.nodes.push_back(copy1);

  Node res1{};
  res1.kind = OpKind::Saxpy;
  res1.in = TensorId::X; res1.out = TensorId::X2;
  res1.n = S * D; res1.alpha = one;
  g.nodes.push_back(res1);

  Node ln2{};
  ln2.kind = OpKind::LayerNorm;
  ln2.in = TensorId::X2; ln2.in2 = TensorId::G2; ln2.in3 = TensorId::B2;
  ln2.out = TensorId::H2;
  ln2.rows = S; ln2.cols = D; ln2.ldx = D; ln2.ldy = D; ln2.eps = kEps;
  g.nodes.push_back(ln2);

  Node mlp1{};
  mlp1.kind = OpKind::Gemm;
  mlp1.in = TensorId::W1; mlp1.in2 = TensorId::H2; mlp1.out = TensorId::F1;
  mlp1.m = F; mlp1.n = S; mlp1.k = D;
  mlp1.transa = 0; mlp1.transb = 0;
  mlp1.lda = F; mlp1.ldb = D; mlp1.ldc = F;
  mlp1.alpha = one; mlp1.beta = zero;
  g.nodes.push_back(mlp1);

  Node f1bias{};
  f1bias.kind = OpKind::AddBias;
  f1bias.in = TensorId::F1; f1bias.in2 = TensorId::Bf1;
  f1bias.out = TensorId::F1;
  f1bias.rows = S; f1bias.cols = F; f1bias.ldx = F; f1bias.ldy = F;
  g.nodes.push_back(f1bias);

  Node gelu{};
  gelu.kind = OpKind::Gelu;
  gelu.in = TensorId::F1; gelu.out = TensorId::Act;
  gelu.rows = S; gelu.cols = F; gelu.ldx = F; gelu.ldy = F;
  gelu.mode = 1;  // tanh form, matching the block reference
  g.nodes.push_back(gelu);

  Node mlp2{};
  mlp2.kind = OpKind::Gemm;
  mlp2.in = TensorId::W2; mlp2.in2 = TensorId::Act; mlp2.out = TensorId::F2;
  mlp2.m = D; mlp2.n = S; mlp2.k = F;
  mlp2.transa = 0; mlp2.transb = 0;
  mlp2.lda = D; mlp2.ldb = F; mlp2.ldc = D;
  mlp2.alpha = one; mlp2.beta = zero;
  g.nodes.push_back(mlp2);

  Node f2bias{};
  f2bias.kind = OpKind::AddBias;
  f2bias.in = TensorId::F2; f2bias.in2 = TensorId::Bf2;
  f2bias.out = TensorId::F2;
  f2bias.rows = S; f2bias.cols = D; f2bias.ldx = D; f2bias.ldy = D;
  g.nodes.push_back(f2bias);

  Node copy2{};
  copy2.kind = OpKind::Copy;
  copy2.in = TensorId::F2; copy2.out = TensorId::Y;
  copy2.copy_bytes = (int)((size_t)S * D * sizeof(float));
  g.nodes.push_back(copy2);

  Node res2{};
  res2.kind = OpKind::Saxpy;
  res2.in = TensorId::X2; res2.out = TensorId::Y;
  res2.n = S * D; res2.alpha = one;
  g.nodes.push_back(res2);

  return g;
}

void fuse_graph(Graph& g, FusionStats& stats) {
  // 1. Consecutive same-shape bias adds whose head slices advance by one head
  // become one strided-batched launch.
  {
    std::vector<Node> out;
    out.reserve(g.nodes.size());
    size_t i = 0;
    while (i < g.nodes.size()) {
      if (g.nodes[i].kind != OpKind::AddBias) {
        out.push_back(g.nodes[i++]);
        continue;
      }
      const Node base = g.nodes[i];
      size_t run = 1;
      while (i + run < g.nodes.size()) {
        const Node& n = g.nodes[i + run];
        if (n.kind != OpKind::AddBias || n.in != base.in ||
            n.in2 != base.in2 || n.out != base.out ||
            n.rows != base.rows || n.cols != base.cols ||
            n.ldx != base.ldx || n.ldy != base.ldy)
          break;
        const long long k = (long long)run;
        if (n.in_off != base.in_off + k * (long long)base.rows * base.ldx)
          break;
        if (n.in2_off != base.in2_off + k * (long long)base.cols)
          break;
        if (n.out_off != base.out_off + k * (long long)base.rows * base.ldy)
          break;
        ++run;
      }
      if (run >= 2) {
        Node bn = base;
        bn.kind = OpKind::AddBiasBatched;
        bn.batch = (int)run;
        bn.strideA = (long long)base.rows * base.ldx;
        bn.strideB = (long long)base.cols;
        bn.strideC = (long long)base.rows * base.ldy;
        out.push_back(bn);
        stats.batched_groups += 1;
        stats.batched_from += (int)run;
        stats.batched_to += 1;
        i += run;
      } else {
        out.push_back(base);
        ++i;
      }
    }
    g.nodes.swap(out);
  }

  // 2. AddBias followed immediately by GELU on its materialized output becomes
  // one bias+GELU launch. The intermediate buffer is not written.
  {
    std::vector<Node> out;
    out.reserve(g.nodes.size());
    for (size_t i = 0; i < g.nodes.size();) {
      if (i + 1 < g.nodes.size() &&
          g.nodes[i].kind == OpKind::AddBias &&
          g.nodes[i + 1].kind == OpKind::Gelu) {
        const Node& b = g.nodes[i];
        const Node& ge = g.nodes[i + 1];
        if (ge.in == b.out && ge.in_off == b.out_off &&
            b.rows == ge.rows && b.cols == ge.cols && b.ldy == ge.ldx) {
          Node fused{};
          fused.kind = OpKind::GeluBias;
          fused.in = b.in; fused.in_off = b.in_off;
          fused.in2 = b.in2; fused.in2_off = b.in2_off;
          fused.out = ge.out; fused.out_off = ge.out_off;
          fused.rows = b.rows; fused.cols = b.cols;
          fused.ldx = b.ldx; fused.ldy = ge.ldy;
          fused.mode = ge.mode;
          out.push_back(fused);
          stats.bias_gelu += 1;
          i += 2;
          continue;
        }
      }
      out.push_back(g.nodes[i++]);
    }
    g.nodes.swap(out);
  }

  // 3. Causal attention expands into its two existing grxBLAS GEMMs and one
  // fused causal-softmax kernel launch. Non-causal attention is left alone:
  // it has no mask launch to remove.
  {
    std::vector<Node> out;
    out.reserve(g.nodes.size());
    for (const Node& n : g.nodes) {
      if (n.kind != OpKind::Attention || n.mode != 1) {
        out.push_back(n);
        continue;
      }
      const float scale = 1.0f / std::sqrt((float)n.head_dim);

      Node scores{};
      scores.kind = OpKind::GemmStrided;
      scores.in = n.in2;      // K
      scores.in2 = n.in;      // Q
      scores.out = n.aux;     // workspace
      scores.m = n.seq; scores.n = n.seq; scores.k = n.head_dim;
      scores.transa = 1; scores.transb = 0;
      scores.lda = n.head_dim; scores.ldb = n.head_dim;
      scores.ldc = n.seq;
      scores.alpha = scale; scores.beta = 0.0f;
      scores.batch = n.heads;
      scores.strideA = (long long)n.seq * n.head_dim;
      scores.strideB = (long long)n.seq * n.head_dim;
      scores.strideC = (long long)n.seq * n.seq;

      Node softmax{};
      softmax.kind = OpKind::CausalSoftmax;
      softmax.in = n.aux; softmax.out = n.aux;
      softmax.rows = n.heads * n.seq;
      softmax.cols = n.seq;
      softmax.ldx = n.seq; softmax.ldy = n.seq;

      Node outgemm{};
      outgemm.kind = OpKind::GemmStrided;
      outgemm.in = n.in3;     // V
      outgemm.in2 = n.aux;    // softmax scores
      outgemm.out = n.out;    // attention output
      outgemm.m = n.head_dim; outgemm.n = n.seq; outgemm.k = n.seq;
      outgemm.transa = 0; outgemm.transb = 0;
      outgemm.lda = n.head_dim; outgemm.ldb = n.seq;
      outgemm.ldc = n.head_dim;
      outgemm.alpha = 1.0f; outgemm.beta = 0.0f;
      outgemm.batch = n.heads;
      outgemm.strideA = (long long)n.seq * n.head_dim;
      outgemm.strideB = (long long)n.seq * n.seq;
      outgemm.strideC = (long long)n.seq * n.head_dim;

      out.push_back(scores);
      out.push_back(softmax);
      out.push_back(outgemm);
      stats.mask_softmax += 1;
    }
    g.nodes.swap(out);
  }
}

struct ProtoModule {
  grxModule_t mod = nullptr;
  grxFunction_t add_bias_batched = nullptr;
  grxFunction_t gelu_bias = nullptr;
  grxFunction_t causal_softmax = nullptr;
};

struct RowShape {
  unsigned gx = 1, gy = 1, block = 1, wpb = 1, warps = 1;
};

RowShape row_shape(int rows, int batch, const grxDeviceProp_t& prop) {
  RowShape s;
  const unsigned warp = (unsigned)(prop.warpSize > 0 ? prop.warpSize : 1);
  unsigned wpb = 4u;
  while (wpb > 1u && warp * wpb > (unsigned)prop.maxThreadsPerBlock)
    wpb /= 2u;
  const unsigned gx = ((unsigned)rows + wpb - 1u) / wpb;
  s.gx = gx ? gx : 1u;
  s.gy = batch > 0 ? (unsigned)batch : 1u;
  s.block = warp * wpb;
  s.wpb = wpb;
  s.warps = s.gx * s.gy * wpb;
  return s;
}

int slots_needed(const Graph& g, grxblasHandle_t bh, grxdnnHandle_t dh,
                 const grxDeviceProp_t& prop) {
  int maxn = 0;
  for (const Node& n : g.nodes) {
    int need = 0;
    switch (n.kind) {
      case OpKind::LayerNorm:
      case OpKind::AddBias:
      case OpKind::Gelu:
        need = grxdnnCycleSlotsNeeded(dh, n.rows);
        break;
      case OpKind::Attention:
        need = grxdnnAttentionCycleSlotsNeeded(dh, 1, n.heads, n.seq,
                                               n.head_dim);
        break;
      case OpKind::Gemm:
        need = grxblasCycleSlotsNeeded(bh, n.m, n.n);
        break;
      case OpKind::GemmStrided:
        need = grxblasCycleSlotsNeeded(bh, n.m, n.n) * n.batch;
        break;
      case OpKind::Saxpy:
        need = grxblasCycleSlotsNeeded(bh, n.n, 1);
        break;
      case OpKind::AddBiasBatched:
        need = (int)row_shape(n.rows, n.batch, prop).warps;
        break;
      case OpKind::GeluBias:
      case OpKind::CausalSoftmax:
        need = (int)row_shape(n.rows, 1, prop).warps;
        break;
      case OpKind::Copy:
        need = 0;
        break;
    }
    if (need > maxn) maxn = need;
  }
  return maxn;
}

struct Probe {
  void* dev = nullptr;
  int region_slots = 0;
  int max_regions = 0;
  std::vector<grxCycleSlot> host;

  Probe(int regions, int slots)
      : region_slots(slots), max_regions(regions),
        host((size_t)regions * (size_t)slots) {
    if (grxMalloc(&dev, host.size() * sizeof(grxCycleSlot)) != grxSuccess)
      dev = nullptr;
  }
  ~Probe() { if (dev) grxFree(dev); }
  Probe(const Probe&) = delete;
  Probe& operator=(const Probe&) = delete;

  grxCycleSlot* region(int i) const {
    return (grxCycleSlot*)dev + (size_t)i * (size_t)region_slots;
  }
  bool clear() {
    return dev && grxMemset(dev, 0, host.size() * sizeof(grxCycleSlot)) ==
                      grxSuccess;
  }
  bool fetch() {
    return dev && grxMemcpy(host.data(), dev,
                            host.size() * sizeof(grxCycleSlot),
                            grxMemcpyDefault) == grxSuccess;
  }
};

struct Mark {
  int region = -1;
  int launches = 1;
  bool multi = false;
  int nregions = 0;
  grxdnnCycleRegion_t regions[8];
};

struct CycleTotals {
  uint64_t span = 0;
  uint64_t preamble = 0;
  int launches = 0;
  int warps = 0;
  int maxLive = 0;
  int occupancy = 0;
  bool overOccupancy = false;
  bool valid = true;
};

struct ExecCtx {
  grxblasHandle_t bh = nullptr;
  grxdnnHandle_t dh = nullptr;
  const ProtoModule* proto = nullptr;
  const grxDeviceProp_t* prop = nullptr;
  size_t ws_bytes = 0;
  Probe* probe = nullptr;
  int next_region = 0;
  std::vector<Mark>* marks = nullptr;
  bool ok = true;
};

void fail_node(ExecCtx& ctx, const char* what, const char* detail) {
  std::printf("  FAIL  %s (%s)\n", what, detail);
  ctx.ok = false;
}

bool execute_node(const Node& n, const Buffers& b, ExecCtx& ctx) {
  const uint64_t custom_cycles =
      (ctx.probe && ctx.next_region > 0)
          ? (uint64_t)(uintptr_t)ctx.probe->region(ctx.next_region - 1)
          : 0;

  switch (n.kind) {
    case OpKind::LayerNorm: {
      const grxdnnStatus_t st = grxdnnLayerNormForward(
          ctx.dh, n.rows, n.cols, cp_f(b, n.in, n.in_off), n.ldx,
          cp_f(b, n.in2, n.in2_off), cp_f(b, n.in3, n.in3_off), n.eps,
          fp(b, n.out, n.out_off), n.ldy);
      if (st != GRXDNN_STATUS_SUCCESS) {
        fail_node(ctx, "layernorm", grxdnnGetStatusString(st));
        return false;
      }
      break;
    }
    case OpKind::Gemm: {
      const grxblasStatus_t st = grxblasSgemm(
          ctx.bh, n.transa ? GRXBLAS_OP_T : GRXBLAS_OP_N,
          n.transb ? GRXBLAS_OP_T : GRXBLAS_OP_N, n.m, n.n, n.k,
          &n.alpha, cp_f(b, n.in, n.in_off), n.lda,
          cp_f(b, n.in2, n.in2_off), n.ldb, &n.beta,
          fp(b, n.out, n.out_off), n.ldc);
      if (st != GRXBLAS_STATUS_SUCCESS) {
        fail_node(ctx, "gemm", grxblasGetStatusString(st));
        return false;
      }
      break;
    }
    case OpKind::GemmStrided: {
      const grxblasStatus_t st = grxblasSgemmStridedBatched(
          ctx.bh, n.transa ? GRXBLAS_OP_T : GRXBLAS_OP_N,
          n.transb ? GRXBLAS_OP_T : GRXBLAS_OP_N, n.m, n.n, n.k,
          &n.alpha, cp_f(b, n.in, n.in_off), n.lda, n.strideA,
          cp_f(b, n.in2, n.in2_off), n.ldb, n.strideB,
          &n.beta, fp(b, n.out, n.out_off), n.ldc,
          n.strideC, n.batch);
      if (st != GRXBLAS_STATUS_SUCCESS) {
        fail_node(ctx, "gemm strided batched", grxblasGetStatusString(st));
        return false;
      }
      break;
    }
    case OpKind::Attention: {
      const grxdnnStatus_t st = grxdnnAttentionForward(
          ctx.dh, 1, n.heads, n.seq, n.head_dim,
          cp_f(b, n.in, n.in_off), cp_f(b, n.in2, n.in2_off),
          cp_f(b, n.in3, n.in3_off),
          n.mode ? GRXDNN_ATTN_MASK_CAUSAL : GRXDNN_ATTN_MASK_NONE,
          b.ptr(n.aux), ctx.ws_bytes,
          fp(b, n.out, n.out_off));
      if (st != GRXDNN_STATUS_SUCCESS) {
        fail_node(ctx, "attention", grxdnnGetStatusString(st));
        return false;
      }
      break;
    }
    case OpKind::AddBias: {
      const grxdnnStatus_t st = grxdnnAddBiasForward(
          ctx.dh, n.rows, n.cols, cp_f(b, n.in, n.in_off), n.ldx,
          cp_f(b, n.in2, n.in2_off),
          fp(b, n.out, n.out_off), n.ldy);
      if (st != GRXDNN_STATUS_SUCCESS) {
        fail_node(ctx, "add bias", grxdnnGetStatusString(st));
        return false;
      }
      break;
    }
    case OpKind::Gelu: {
      const grxdnnStatus_t st = grxdnnGeluForward(
          ctx.dh, n.rows, n.cols, cp_f(b, n.in, n.in_off), n.ldx,
          n.mode ? GRXDNN_GELU_TANH : GRXDNN_GELU_EXACT,
          fp(b, n.out, n.out_off), n.ldy);
      if (st != GRXDNN_STATUS_SUCCESS) {
        fail_node(ctx, "gelu", grxdnnGetStatusString(st));
        return false;
      }
      break;
    }
    case OpKind::AddBiasBatched: {
      const RowShape sh = row_shape(n.rows, n.batch, *ctx.prop);
      fusion_bias_batched_args args{};
      args.abi_version = BLOCK_FUSION_ABI_VERSION;
      args.rows = (uint32_t)n.rows;
      args.cols = (uint32_t)n.cols;
      args.batch = (uint32_t)n.batch;
      args.ldx = n.ldx;
      args.ldy = n.ldy;
      args.x = (uint64_t)(uintptr_t)cp_f(b, n.in, n.in_off);
      args.bias = (uint64_t)(uintptr_t)cp_f(b, n.in2, n.in2_off);
      args.y = (uint64_t)(uintptr_t)fp(b, n.out, n.out_off);
      args.batch_stride_x = n.strideA;
      args.batch_stride_bias = n.strideB;
      args.batch_stride_y = n.strideC;
      args.cycles = custom_cycles;
      const grxError_t e = grxLaunchFunction(
          ctx.proto->add_bias_batched, dim3_t{sh.gx, sh.gy, 1},
          dim3_t{sh.block, 1, 1}, &args, sizeof(args), 0, nullptr);
      if (e != grxSuccess) {
        fail_node(ctx, "fusion_add_bias_batched", grxGetErrorString(e));
        return false;
      }
      break;
    }
    case OpKind::GeluBias: {
      const RowShape sh = row_shape(n.rows, 1, *ctx.prop);
      fusion_gelu_bias_args args{};
      args.abi_version = BLOCK_FUSION_ABI_VERSION;
      args.rows = (uint32_t)n.rows;
      args.cols = (uint32_t)n.cols;
      args.ldx = n.ldx;
      args.ldy = n.ldy;
      args.mode = (uint32_t)n.mode;
      args.x = (uint64_t)(uintptr_t)cp_f(b, n.in, n.in_off);
      args.bias = (uint64_t)(uintptr_t)cp_f(b, n.in2, n.in2_off);
      args.y = (uint64_t)(uintptr_t)fp(b, n.out, n.out_off);
      args.cycles = custom_cycles;
      const grxError_t e = grxLaunchFunction(
          ctx.proto->gelu_bias, dim3_t{sh.gx, 1, 1},
          dim3_t{sh.block, 1, 1}, &args, sizeof(args), 0, nullptr);
      if (e != grxSuccess) {
        fail_node(ctx, "fusion_gelu_bias", grxGetErrorString(e));
        return false;
      }
      break;
    }
    case OpKind::CausalSoftmax: {
      const RowShape sh = row_shape(n.rows, 1, *ctx.prop);
      fusion_causal_softmax_args args{};
      args.abi_version = BLOCK_FUSION_ABI_VERSION;
      args.rows = (uint32_t)n.rows;
      args.cols = (uint32_t)n.cols;
      args.ld = n.ldx;
      args.scores = (uint64_t)(uintptr_t)cp_f(b, n.in, n.in_off);
      args.cycles = custom_cycles;
      const grxError_t e = grxLaunchFunction(
          ctx.proto->causal_softmax, dim3_t{sh.gx, 1, 1},
          dim3_t{sh.block, 1, 1}, &args, sizeof(args), 0, nullptr);
      if (e != grxSuccess) {
        fail_node(ctx, "fusion_causal_softmax", grxGetErrorString(e));
        return false;
      }
      break;
    }
    case OpKind::Copy: {
      const grxError_t e = grxMemcpy(
          b.ptr(n.out), b.ptr(n.in), (size_t)n.copy_bytes, grxMemcpyDefault);
      if (e != grxSuccess) {
        fail_node(ctx, "copy", grxGetErrorString(e));
        return false;
      }
      break;
    }
    case OpKind::Saxpy: {
      const grxblasStatus_t st = grxblasSaxpy(
          ctx.bh, n.n, &n.alpha, cp_f(b, n.in, n.in_off), 1,
          fp(b, n.out, n.out_off), 1);
      if (st != GRXBLAS_STATUS_SUCCESS) {
        fail_node(ctx, "saxpy", grxblasGetStatusString(st));
        return false;
      }
      break;
    }
  }
  return true;
}

bool execute_graph(const Graph& g, const Buffers& b, ExecCtx& ctx) {
  ctx.ok = true;
  for (const Node& n : g.nodes) {
    if (n.kind == OpKind::Copy) {
      if (!execute_node(n, b, ctx)) return false;
      continue;
    }

    int r = -1;
    Mark mark{};
    if (ctx.probe) {
      if (ctx.next_region >= ctx.probe->max_regions) {
        fail_node(ctx, "probe regions exhausted", "increase kMaxProbeRegions");
        return false;
      }
      r = ctx.next_region++;
      mark.region = r;
      if (n.kind == OpKind::LayerNorm || n.kind == OpKind::AddBias ||
          n.kind == OpKind::Gelu || n.kind == OpKind::Attention) {
        const grxdnnStatus_t ps = grxdnnSetCycleProbe(
            ctx.dh, ctx.probe->region(r), ctx.probe->region_slots);
        if (ps != GRXDNN_STATUS_SUCCESS) {
          fail_node(ctx, "grxdnnSetCycleProbe", grxdnnGetStatusString(ps));
          return false;
        }
      } else if (n.kind == OpKind::Gemm || n.kind == OpKind::GemmStrided ||
                 n.kind == OpKind::Saxpy) {
        const grxblasStatus_t ps = grxblasSetCycleProbe(
            ctx.bh, ctx.probe->region(r), ctx.probe->region_slots);
        if (ps != GRXBLAS_STATUS_SUCCESS) {
          fail_node(ctx, "grxblasSetCycleProbe", grxblasGetStatusString(ps));
          return false;
        }
      }
    }

    if (!execute_node(n, b, ctx)) return false;

    if (ctx.probe && n.kind == OpKind::Attention) {
      int count = 0;
      grxdnnCycleRegion_t tmp[8];
      const grxdnnStatus_t gs = grxdnnGetCycleRegions(ctx.dh, tmp, 8, &count);
      if (gs != GRXDNN_STATUS_SUCCESS || count <= 0 || count > 8) {
        fail_node(ctx, "grxdnnGetCycleRegions", "attention regions");
        return false;
      }
      mark.multi = true;
      mark.nregions = count;
      mark.launches = count;
      for (int i = 0; i < count; ++i) mark.regions[i] = tmp[i];
    }

    if (ctx.marks && ctx.probe) ctx.marks->push_back(mark);
  }
  return ctx.ok;
}

struct CapturedGraph {
  grxGraph_t graph = nullptr;
  std::vector<Mark> marks;
  int launches = 0;
  int copies = 0;
};

bool capture_graph(const Graph& g, const Buffers& b, ExecCtx& base,
                   Probe& probe, CapturedGraph* out, const char* label) {
  out->marks.clear();
  base.probe = &probe;
  base.next_region = 0;
  base.marks = &out->marks;

  if (grxGraphBeginCapture(nullptr) != grxSuccess) {
    std::printf("  FAIL  %s: could not begin graph capture\n", label);
    base.probe = nullptr; base.marks = nullptr;
    return false;
  }
  const bool executed = execute_graph(g, b, base);
  if (!executed) {
    grxGraph_t junk = nullptr;
    grxGraphEndCapture(&junk);
    if (junk) grxGraphDestroy(junk);
    base.probe = nullptr; base.marks = nullptr;
    grxdnnSetCycleProbe(base.dh, nullptr, 0);
    grxblasSetCycleProbe(base.bh, nullptr, 0);
    return false;
  }
  if (grxGraphEndCapture(&out->graph) != grxSuccess || !out->graph) {
    std::printf("  FAIL  %s: could not end graph capture\n", label);
    base.probe = nullptr; base.marks = nullptr;
    return false;
  }
  base.probe = nullptr; base.marks = nullptr;
  grxdnnSetCycleProbe(base.dh, nullptr, 0);
  grxblasSetCycleProbe(base.bh, nullptr, 0);

  int launches = 0, copies = 0;
  for (size_t i = 0; i < grxGraphOpCount(out->graph); ++i) {
    grxGraphOpDesc d{};
    if (grxGraphGetOpDesc(out->graph, i, &d) != grxSuccess) {
      std::printf("  FAIL  %s: could not inspect graph op %zu\n", label, i);
      return false;
    }
    if (d.kind == GRX_GRAPH_OP_LAUNCH) ++launches;
    else ++copies;
  }
  int marked = 0;
  for (const Mark& m : out->marks) marked += m.launches;
  if (marked != launches) {
    std::printf("  FAIL  %s: graph recorded %d launches, probes marked %d\n",
                label, launches, marked);
    return false;
  }
  out->launches = launches;
  out->copies = copies;
  std::printf("  graph %-7s: %2d launches, %d copies, %zu tagged nodes\n",
              label, launches, copies, out->marks.size());
  return true;
}

void fold_summary(const grxCycleSummary& s, CycleTotals* t) {
  if (s.warps == 0) {
    t->valid = false;
    return;
  }
  t->warps += s.warps;
  if (s.maxLive > t->maxLive) t->maxLive = s.maxLive;
  if (t->occupancy > 0 && s.maxLive > t->occupancy) {
    t->overOccupancy = true;
    t->valid = false;
    return;
  }
  t->preamble += s.firstStart;
  t->launches += 1;
  if (s.spanCrossesCores) t->span += s.crossCoreSpan;
  else if (s.spanIsValid) t->span += s.span;
  else t->valid = false;
}

bool summarize_marks(const Probe& probe, const std::vector<Mark>& marks,
                     int expected_launches, int occupancy,
                     CycleTotals* totals, const char* label) {
  *totals = CycleTotals{};
  totals->occupancy = occupancy;
  const grxCycleSlot* host = probe.host.data();
  for (const Mark& m : marks) {
    const grxCycleSlot* base =
        host + (size_t)m.region * (size_t)probe.region_slots;
    if (m.multi) {
      for (int i = 0; i < m.nregions; ++i) {
        const int off = m.regions[i].offset;
        const int len = m.regions[i].slots;
        if (off < 0 || len <= 0 || off + len > probe.region_slots) {
          totals->valid = false;
          continue;
        }
        grxCycleSummary s{};
        grxCycleSummarize(base + off, len, &s);
        fold_summary(s, totals);
      }
    } else {
      grxCycleSummary s{};
      grxCycleSummarize(base, probe.region_slots, &s);
      fold_summary(s, totals);
    }
  }
  if (totals->launches != expected_launches) {
    std::printf("  FAIL  %s: counted %d probed launches, expected %d\n",
                label, totals->launches, expected_launches);
    totals->valid = false;
  }
  if (totals->overOccupancy) {
    std::printf("  FAIL  %s: maxLive %d exceeds device occupancy %d -- "
                "slots span more than one launch\n",
                label, totals->maxLive, occupancy);
    totals->valid = false;
  }
  if (!totals->valid) {
    std::printf("  FAIL  %s: some launches produced no valid span\n", label);
    return false;
  }
  return true;
}

bool replay_measured(CapturedGraph& cg, Probe& probe, int occupancy,
                     CycleTotals* totals, const char* label) {
  if (!probe.clear()) {
    std::printf("  FAIL  %s: could not clear probe buffer\n", label);
    return false;
  }
  if (grxGraphLaunch(cg.graph, nullptr) != grxSuccess) {
    std::printf("  FAIL  %s: graph replay failed\n", label);
    return false;
  }
  if (!probe.fetch()) {
    std::printf("  FAIL  %s: could not read probe buffer\n", label);
    return false;
  }
  return summarize_marks(probe, cg.marks, cg.launches, occupancy, totals,
                         label);
}

bool run_direct_measured(const Graph& g, const Buffers& b, ExecCtx& base,
                         Probe& probe, int occupancy, CycleTotals* totals,
                         std::vector<Mark>* marks_out, const char* label) {
  marks_out->clear();
  if (!probe.clear()) {
    std::printf("  FAIL  %s: could not clear probe buffer\n", label);
    return false;
  }
  base.probe = &probe;
  base.next_region = 0;
  base.marks = marks_out;
  const bool executed = execute_graph(g, b, base);
  base.probe = nullptr;
  base.marks = nullptr;
  grxdnnSetCycleProbe(base.dh, nullptr, 0);
  grxblasSetCycleProbe(base.bh, nullptr, 0);
  if (!executed || grxDeviceSynchronize() != grxSuccess) {
    std::printf("  FAIL  %s: direct execution failed\n", label);
    return false;
  }
  if (!probe.fetch()) {
    std::printf("  FAIL  %s: could not read probe buffer\n", label);
    return false;
  }
  int expected = 0;
  for (const Mark& m : *marks_out) expected += m.launches;
  return summarize_marks(probe, *marks_out, expected, occupancy, totals,
                         label);
}

bool warmup_libraries(grxblasHandle_t bh, grxdnnHandle_t dh) {
  // Settle the two one-time context queries outside capture: grxBLAS's own
  // sgemm context reads its kernel shape at first use, and grxDNN's attention
  // owns an internal grxBLAS handle that does the same. The other library
  // calls have no lazy device work beyond the module both contexts share.
  Buffer buf(1024 * sizeof(float));
  if (!buf.p) return false;
  grxMemset(buf.p, 0, buf.bytes);
  float* p = buf.f();
  const float one = 1.0f, zero = 0.0f;

  if (grxblasSgemm(bh, GRXBLAS_OP_N, GRXBLAS_OP_N, 1, 1, 1, &one,
                   p, 1, p + 4, 1, &zero, p + 8, 1) !=
      GRXBLAS_STATUS_SUCCESS)
    return false;

  float* q = p + 16;
  float* k = q + 16;
  float* v = k + 16;
  float* a = v + 16;
  float* ws = a + 16;
  if (grxdnnAttentionForward(dh, 1, 1, 1, 1, q, k, v,
                             GRXDNN_ATTN_MASK_CAUSAL, ws,
                             16 * sizeof(float), a) != GRXDNN_STATUS_SUCCESS)
    return false;
  if (grxDeviceSynchronize() != grxSuccess) return false;
  return true;
}

bool calibrate_mcycle(grxdnnHandle_t dh) {
  const int S = 4, D = 8;
  Buffer bx((size_t)S * D * sizeof(float));
  Buffer bg((size_t)D * sizeof(float));
  Buffer bb((size_t)D * sizeof(float));
  Buffer by((size_t)S * D * sizeof(float));
  if (!bx.p || !bg.p || !bb.p || !by.p) return false;
  grxMemset(bx.p, 0, bx.bytes);
  grxMemset(bg.p, 0, bg.bytes);
  grxMemset(bb.p, 0, bb.bytes);

  Probe probe(1, 64);
  if (!probe.dev) return false;
  bool got_all = true;
  for (int i = 0; i < kCalibN && got_all; ++i) {
    if (!probe.clear()) { got_all = false; break; }
    const grxdnnStatus_t ps =
        grxdnnSetCycleProbe(dh, probe.region(0), probe.region_slots);
    if (ps != GRXDNN_STATUS_SUCCESS) { got_all = false; break; }
    const grxdnnStatus_t st = grxdnnLayerNormForward(
        dh, S, D, bx.f(), D, bg.f(), bb.f(), kEps, by.f(), D);
    grxDeviceSynchronize();
    if (st != GRXDNN_STATUS_SUCCESS) { got_all = false; break; }
    if (!probe.fetch()) { got_all = false; break; }
    grxCycleSummary s{};
    grxCycleSummarize(probe.host.data(), probe.region_slots, &s);
    if (s.warps == 0) { got_all = false; break; }
    g_calib[i] = s.firstStart;
  }
  grxdnnSetCycleProbe(dh, nullptr, 0);
  if (got_all) {
    bool climbing = true;
    for (int i = 1; i < kCalibN; ++i)
      if (g_calib[i] <= g_calib[i - 1]) climbing = false;
    const bool grew =
        g_calib[kCalibN - 1] > g_calib[0] + g_calib[0] / 10;
    g_mcycle_resets = (climbing && grew) ? 0 : 1;
  }
  std::printf("MCYCLE restarts per launch: %s\n  %d identical launches read",
              g_mcycle_resets == 1 ? "yes" :
              g_mcycle_resets == 0 ? "NO -- absolute preamble reports -1"
                                   : "could not establish",
              kCalibN);
  for (int i = 0; i < kCalibN; ++i)
    std::printf(" %llu", (unsigned long long)g_calib[i]);
  std::printf("\n");
  return g_mcycle_resets != -1;
}

struct StageRun {
  const char* name;
  TensorId id;
  const std::vector<float>* want;
  bool fused_observable;
};

std::vector<float> read_tensor(const Buffers& b, TensorId id) {
  std::vector<float> got(b.elems(id));
  if (!got.empty())
    grxMemcpy(got.data(), b.ptr(id), got.size() * sizeof(float),
              grxMemcpyDefault);
  return got;
}

bool compare_ref(const Case& c, const Buffers& b,
                 const std::vector<StageRun>& stages, const char* label,
                 bool fused, double tol, int* checked_out) {
  int checked = 0;
  for (const StageRun& st : stages) {
    if (fused && !st.fused_observable) continue;
    const std::vector<float> got = read_tensor(b, st.id);
    const std::vector<float>& want = *st.want;
    if (got.size() != want.size()) {
      std::printf("  FAIL  %s %-4s size %zu, want %zu\n", label, st.name,
                  got.size(), want.size());
      return false;
    }
    double worst = 0.0;
    size_t at = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      const double d = std::fabs((double)got[i] - (double)want[i]);
      if (d > worst) { worst = d; at = i; }
    }
    if (worst > tol) {
      std::printf("  FAIL  %s %-4s worst |diff| %.3g at [%zu] "
                  "(got %.9g, want %.9g)\n",
                  label, st.name, worst, at, (double)got[at],
                  (double)want[at]);
      return false;
    }
    ++checked;
  }
  (void)c;
  *checked_out = checked;
  return true;
}

bool compare_fused_bitwise(const Buffers& b,
                           const std::vector<StageRun>& stages,
                           const std::vector<std::vector<float>>& unfused) {
  size_t compared = 0;
  int compared_stages = 0;
  for (size_t si = 0; si < stages.size(); ++si) {
    if (!stages[si].fused_observable) continue;
    const std::vector<float> got = read_tensor(b, stages[si].id);
    const std::vector<float>& want = unfused[si];
    if (got.size() != want.size()) {
      std::printf("  FAIL  fused %-4s size changed\n", stages[si].name);
      return false;
    }
    size_t bad = 0, at = 0;
    uint32_t gb = 0, wb = 0;
    for (size_t i = 0; i < want.size(); ++i) {
      uint32_t a, w;
      std::memcpy(&a, &got[i], sizeof(a));
      std::memcpy(&w, &want[i], sizeof(w));
      if (a != w) {
        if (bad == 0) { at = i; gb = a; wb = w; }
        ++bad;
      }
    }
    if (bad) {
      std::printf("  FAIL  fused %-4s differs from unfused at %zu values; "
                  "first [%zu] bits %08x vs %08x\n",
                  stages[si].name, bad, at, gb, wb);
      return false;
    }
    compared += want.size();
    ++compared_stages;
  }
  std::printf("  ok    fused vs unfused: bitwise equal at %d stages "
              "(%zu floats)\n", compared_stages, compared);
  return true;
}

void report_metrics(const CycleTotals& u, const CycleTotals& f,
                    int copies_u, int copies_f);

Case make_micro_case() {
  Case c{};
  c.seq = 4; c.dim = 8; c.heads = 2; c.ff = 16; c.causal = 1;
  const size_t S = c.seq, D = c.dim, F = c.ff;
  auto fill = [](std::vector<float>& v, size_t n, float seed) {
    v.resize(n);
    for (size_t i = 0; i < n; ++i)
      v[i] = std::sin((float)(i + 1) * 0.37f + seed) * 0.25f;
  };
  fill(c.x, S * D, 0.1f);
  fill(c.g1, D, 0.2f); fill(c.b1, D, 0.3f);
  fill(c.g2, D, 0.4f); fill(c.b2, D, 0.5f);
  fill(c.Wq, D * D, 0.6f); fill(c.Wk, D * D, 0.7f);
  fill(c.Wv, D * D, 0.8f);
  fill(c.bq, D, 0.9f); fill(c.bk, D, 1.0f); fill(c.bv, D, 1.1f);
  fill(c.Wo, D * D, 1.2f); fill(c.bo, D, 1.3f);
  fill(c.W1, D * F, 1.4f); fill(c.bf1, F, 1.5f);
  fill(c.W2, F * D, 1.6f); fill(c.bf2, D, 1.7f);
  fill(c.h1, S * D, 1.8f);
  fill(c.q, S * D, 1.9f); fill(c.k, S * D, 2.0f);
  fill(c.v, S * D, 2.1f); fill(c.a, S * D, 2.2f);
  fill(c.p, S * D, 2.3f); fill(c.x2, S * D, 2.4f);
  fill(c.h2, S * D, 2.5f); fill(c.f1, S * F, 2.6f);
  fill(c.act, S * F, 2.7f); fill(c.f2, S * D, 2.8f);
  fill(c.y, S * D, 2.9f);
  return c;
}

Graph build_micro_graph(const Case& c) {
  const int S = (int)c.seq, D = (int)c.dim, H = (int)c.heads;
  const int F = (int)c.ff, Dh = D / H;
  Graph g;

  // One QKV-bias group (H runs) with separate input and output buffers.
  for (int hh = 0; hh < H; ++hh) {
    Node bias{};
    bias.kind = OpKind::AddBias;
    bias.in = TensorId::H1; bias.in2 = TensorId::Bq; bias.out = TensorId::Q;
    bias.in_off = bias.out_off = (long long)hh * S * Dh;
    bias.in2_off = (long long)hh * Dh;
    bias.rows = S; bias.cols = Dh; bias.ldx = Dh; bias.ldy = Dh;
    g.nodes.push_back(bias);
  }

  // One bias+GELU pair.
  Node gbias{};
  gbias.kind = OpKind::AddBias;
  gbias.in = TensorId::F1; gbias.in2 = TensorId::Bf1;
  gbias.out = TensorId::Act;
  gbias.rows = S; gbias.cols = F; gbias.ldx = F; gbias.ldy = F;
  g.nodes.push_back(gbias);
  Node gelu{};
  gelu.kind = OpKind::Gelu;
  gelu.in = TensorId::Act; gelu.out = TensorId::Act;
  gelu.rows = S; gelu.cols = F; gelu.ldx = F; gelu.ldy = F;
  gelu.mode = 1;
  g.nodes.push_back(gelu);

  // One causal attention block: 4 unfused launches, 3 fused launches.
  Node attn{};
  attn.kind = OpKind::Attention;
  attn.in = TensorId::Q; attn.in2 = TensorId::K; attn.in3 = TensorId::V;
  attn.out = TensorId::A; attn.aux = TensorId::Ws;
  attn.seq = S; attn.heads = H; attn.head_dim = Dh; attn.mode = 1;
  g.nodes.push_back(attn);
  return g;
}

bool same_bits(const std::vector<float>& a, const std::vector<float>& b) {
  return a.size() == b.size() &&
         (a.empty() || std::memcmp(a.data(), b.data(),
                                   a.size() * sizeof(float)) == 0);
}

bool rtlsim_fusion_gate(const ProtoModule& proto, grxblasHandle_t bh,
                        grxdnnHandle_t dh, const grxDeviceProp_t& prop,
                        int occupancy) {
  const int before = failures;
  std::printf("fusion micrograph: fused kernels vs unfused primitives "
              "(full block is simx)\n");
  Case c = make_micro_case();
  Buffers b(c);
  if (!b.valid()) {
    std::printf("  FAIL  could not allocate micrograph buffers\n");
    ++failures;
    return false;
  }

  Graph unfused = build_micro_graph(c);
  Graph fused = unfused;
  FusionStats stats;
  fuse_graph(fused, stats);
  std::printf("  fusions: batched bias %d group (%d -> %d launches), "
              "bias+GELU %d, mask+softmax %d\n",
              stats.batched_groups, stats.batched_from, stats.batched_to,
              stats.bias_gelu, stats.mask_softmax);
  expect(stats.batched_groups == 1 && stats.batched_from == 2 &&
             stats.batched_to == 1,
         "batched bias fusions fired as expected");
  expect(stats.bias_gelu == 1,
         "bias+GELU fused its AddBias and GELU pair");
  expect(stats.mask_softmax == 1,
         "mask+softmax fused the causal attention block");

  int need = slots_needed(unfused, bh, dh, prop);
  const int fused_need = slots_needed(fused, bh, dh, prop);
  if (fused_need > need) need = fused_need;
  Probe probe(kMaxProbeRegions, need + 8);
  if (!probe.dev) {
    std::printf("  FAIL  could not allocate probe buffer\n");
    ++failures;
    return false;
  }

  ExecCtx base;
  base.bh = bh; base.dh = dh; base.proto = &proto;
  base.prop = &prop; base.ws_bytes = attention_ws(c);
      CycleTotals u_tot, f_tot;
    std::vector<Mark> um, fm;
    if (prop.backend == GRX_BACKEND_RTLSIM) {
      std::printf("  executing unfused micrograph...\n");
      std::fflush(stdout);
    }
    if (!run_direct_measured(unfused, b, base, probe, occupancy, &u_tot, &um,
                             "micro unfused")) {
    ++failures;
    return false;
  }
  const std::vector<float> uq = read_tensor(b, TensorId::Q);
  const std::vector<float> uact = read_tensor(b, TensorId::Act);
  const std::vector<float> ua = read_tensor(b, TensorId::A);

  if (prop.backend == GRX_BACKEND_RTLSIM) {
    std::printf("  executing fused micrograph...\n");
    std::fflush(stdout);
  }
  if (!run_direct_measured(fused, b, base, probe, occupancy, &f_tot, &fm,
                           "micro fused")) {
    ++failures;
    return false;
  }
  const bool same =
      same_bits(uq, read_tensor(b, TensorId::Q)) &&
      same_bits(uact, read_tensor(b, TensorId::Act)) &&
      same_bits(ua, read_tensor(b, TensorId::A));
  expect(same, "fused micrograph matches unfused primitives bitwise "
               "at Q, Act and A");
  if (same) {
    std::printf("        %zu floats compared, 0 differences\n",
                uq.size() + uact.size() + ua.size());
  }
  expect(u_tot.launches == 8,
         "micrograph unfused records 8 launches");
  expect(f_tot.launches == 5,
         "micrograph fused records 5 launches");
  expect(f_tot.launches < u_tot.launches,
         "micrograph fused launches fewer kernels than unfused");
  if (g_mcycle_resets == 1)
    report_metrics(u_tot, f_tot, 0, 0);
  else {
    std::printf("  unfused  %2d launches  span %10llu cycles\n",
                u_tot.launches, (unsigned long long)u_tot.span);
    std::printf("  fused    %2d launches  span %10llu cycles\n",
                f_tot.launches, (unsigned long long)f_tot.span);
    std::printf("  delta    %2d launches saved  span %+lld saved\n",
                u_tot.launches - f_tot.launches,
                (long long)u_tot.span - (long long)f_tot.span);
    std::printf("  preamble -1 and block -1: MCYCLE is cumulative on this "
                "backend\n");
  }
  return failures == before;
}

void report_metrics(const CycleTotals& u, const CycleTotals& f,
                    int copies_u, int copies_f) {
  const int launch_saved = u.launches - f.launches;
  std::printf("  %-7s  %2d launches  %d copies  span %10llu cycles  "
              "preamble %11lld  block %11lld\n",
              "unfused", u.launches, copies_u,
              (unsigned long long)u.span,
              g_mcycle_resets == 1
                  ? (long long)u.preamble
                  : -1LL,
              g_mcycle_resets == 1
                  ? (long long)(u.span + u.preamble)
                  : -1LL);
  std::printf("  %-7s  %2d launches  %d copies  span %10llu cycles  "
              "preamble %11lld  block %11lld\n",
              "fused", f.launches, copies_f,
              (unsigned long long)f.span,
              g_mcycle_resets == 1
                  ? (long long)f.preamble
                  : -1LL,
              g_mcycle_resets == 1
                  ? (long long)(f.span + f.preamble)
                  : -1LL);
  if (g_mcycle_resets == 1) {
    const long long pre_saved =
        (long long)u.preamble - (long long)f.preamble;
    const long long block_u = (long long)(u.span + u.preamble);
    const long long block_f = (long long)(f.span + f.preamble);
    const long long block_saved = block_u - block_f;
    std::printf("  delta    %2d launches saved  span %+lld saved  "
                "preamble %+lld saved  block %+lld saved (%.1f%%)\n",
                launch_saved,
                (long long)u.span - (long long)f.span,
                pre_saved, block_saved,
                block_u ? 100.0 * (double)block_saved / (double)block_u
                        : 0.0);
    std::printf("  per-launch preamble: unfused %llu, fused %llu\n",
                u.launches ? (unsigned long long)(u.preamble / u.launches) : 0ULL,
                f.launches ? (unsigned long long)(f.preamble / f.launches) : 0ULL);
  } else {
    std::printf("  delta    %2d launches saved  span %+lld saved  "
                "preamble -1  block -1 (MCYCLE does not restart per launch "
                "on this backend)\n",
                launch_saved,
                (long long)u.span - (long long)f.span);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const char* ref_path = (argc > 1) ? argv[1] : "tests/libs/block_ref.bin";
  const char* module_path =
      (argc > 2) ? argv[2] : "block_fusion_kernels.vxbin";

  std::vector<Case> cases;
  if (!load_ref(ref_path, &cases)) {
    std::printf("cannot read reference from %s\n"
                "  regenerate with: python3 tests/libs/block_ref.py "
                "--write tests/libs/block_ref.bin\n", ref_path);
    return 1;
  }

  int count = 0;
  if (grxGetDeviceCount(&count) != grxSuccess || count <= 0) {
    std::printf("no devices; skipping\n");
    return 77;
  }
  if (grxSetDevice(0) != grxSuccess) return 1;
  grxDeviceProp_t prop{};
  if (grxGetDeviceProperties(&prop, 0) != grxSuccess) return 1;
  const int occupancy =
      prop.maxWarpsPerMultiProcessor * prop.multiProcessorCount;

  grxblasHandle_t bh = nullptr;
  grxdnnHandle_t dh = nullptr;
  if (grxblasCreate(&bh) != GRXBLAS_STATUS_SUCCESS) return 1;
  if (grxdnnCreate(&dh) != GRXDNN_STATUS_SUCCESS) {
    grxblasDestroy(bh);
    return 1;
  }

  const bool rtlsim = (prop.backend == GRX_BACKEND_RTLSIM);
  std::printf("device: %s, %d SM x %d warps x %d lanes\n", prop.name,
              prop.multiProcessorCount, prop.maxWarpsPerMultiProcessor,
              prop.warpSize);
  std::printf("graph-fusion prototype: MCYCLE spans; %s model cycles, "
              "not hardware performance\n", rtlsim ? "rtlsim" : "simx");
  if (!rtlsim && !warmup_libraries(bh, dh)) {
    std::printf("FAILED: library warm-up failed\n");
    grxdnnDestroy(dh); grxblasDestroy(bh);
    return 1;
  }

  ProtoModule proto;
  if (grxModuleLoad(&proto.mod, module_path) != grxSuccess) {
    std::printf("FAILED: cannot load prototype kernel module %s\n",
                module_path);
    grxdnnDestroy(dh); grxblasDestroy(bh);
    return 1;
  }
  if (grxModuleGetFunction(&proto.add_bias_batched, proto.mod,
                           "fusion_add_bias_batched") != grxSuccess ||
      grxModuleGetFunction(&proto.gelu_bias, proto.mod,
                           "fusion_gelu_bias") != grxSuccess ||
      grxModuleGetFunction(&proto.causal_softmax, proto.mod,
                           "fusion_causal_softmax") != grxSuccess) {
    std::printf("FAILED: prototype kernel module is missing a fused kernel\n");
    grxModuleUnload(proto.mod);
    grxdnnDestroy(dh); grxblasDestroy(bh);
    return 1;
  }

  if (rtlsim) {
    std::printf("calibrating MCYCLE...\n");
    std::fflush(stdout);
  }
  if (!calibrate_mcycle(dh)) {
    std::printf("FAILED: could not calibrate MCYCLE\n");
    grxModuleUnload(proto.mod);
    grxdnnDestroy(dh); grxblasDestroy(bh);
    return 1;
  }

  if (rtlsim) {
    rtlsim_fusion_gate(proto, bh, dh, prop, occupancy);
    grxModuleUnload(proto.mod);
    grxdnnDestroy(dh);
    grxblasDestroy(bh);
    std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED",
                failures, failures == 1 ? "" : "s");
    return failures ? 1 : 0;
  }

  // The full three-case block sweep is a simx measurement. On rtlsim a
  // 20-plus-launch block takes many minutes per replay, so the gate runs the
  // bounded fusion micrograph above instead.
  int ran_cases = 0;
  for (const Case& c : cases) {
    ++ran_cases;
    const int S = (int)c.seq, D = (int)c.dim, H = (int)c.heads;
    const int F = (int)c.ff, Dh = D / H;
    std::printf("\nS=%d D=%d H=%d F=%d%s\n", S, D, H, F,
                c.causal ? " causal" : "");

    Buffers b(c);
    if (!b.valid()) {
      std::printf("  FAIL  could not allocate block buffers\n");
      ++failures;
      continue;
    }

    Graph unfused = build_block_graph(c);
    Graph fused = unfused;
    FusionStats stats;
    fuse_graph(fused, stats);

    std::printf("  fusions: batched QKV bias %d groups (%d -> %d launches), "
                "bias+GELU %d, mask+softmax %d\n",
                stats.batched_groups, stats.batched_from, stats.batched_to,
                stats.bias_gelu, stats.mask_softmax);
    const int expect_groups = (H > 1) ? 3 : 0;
    const int expect_from = (H > 1) ? 3 * H : 0;
    const int expect_to = (H > 1) ? 3 : 0;
    expect(stats.batched_groups == expect_groups &&
               stats.batched_from == expect_from &&
               stats.batched_to == expect_to,
           "batched QKV bias fusions fired as expected");
    expect(stats.bias_gelu == 1,
           "bias+GELU fused the MLP bias and activation");
    expect(stats.mask_softmax == (c.causal ? 1 : 0),
           "mask+softmax fused causal attention only");

    int need_slots = slots_needed(unfused, bh, dh, prop);
    const int fused_need = slots_needed(fused, bh, dh, prop);
    if (fused_need > need_slots) need_slots = fused_need;
    const int region_slots = need_slots + 8;
    Probe probe(kMaxProbeRegions, region_slots);
    if (!probe.dev) {
      std::printf("  FAIL  could not allocate probe buffer\n");
      ++failures;
      continue;
    }

    ExecCtx base;
    base.bh = bh; base.dh = dh; base.proto = &proto;
    base.prop = &prop; base.ws_bytes = attention_ws(c);

    CapturedGraph cgu, cgf;
    if (!capture_graph(unfused, b, base, probe, &cgu, "unfused") ||
        !capture_graph(fused, b, base, probe, &cgf, "fused")) {
      ++failures;
      if (cgu.graph) grxGraphDestroy(cgu.graph);
      if (cgf.graph) grxGraphDestroy(cgf.graph);
      continue;
    }

    const int expected_unfused = 16 + (c.causal ? 1 : 0) + 4 * H;
    const int saved_by_fusions =
        stats.batched_from - stats.batched_to + stats.bias_gelu +
        stats.mask_softmax;
    expect(cgu.launches == expected_unfused,
           "unfused graph records the full block launch count");
    expect(cgf.launches == expected_unfused - saved_by_fusions,
           "fused graph launch count matches the fusion delta");
    expect(cgu.copies == 2 && cgf.copies == 2,
           "fusion leaves the block's two device copies unchanged");

    const std::vector<StageRun> stages = {
        {"h1", TensorId::H1, &c.h1, true},
        {"q", TensorId::Q, &c.q, true},
        {"k", TensorId::K, &c.k, true},
        {"v", TensorId::V, &c.v, true},
        {"a", TensorId::A, &c.a, true},
        {"p", TensorId::P, &c.p, true},
        {"x2", TensorId::X2, &c.x2, true},
        {"h2", TensorId::H2, &c.h2, true},
        {"f1", TensorId::F1, &c.f1, false},
        {"act", TensorId::Act, &c.act, true},
        {"f2", TensorId::F2, &c.f2, true},
        {"y", TensorId::Y, &c.y, true},
    };
    const double tol = 2e-7 * (double)(S + D + Dh + F);
    int checked_unfused = 0, checked_fused = 0;

    CycleTotals u_tot, f_tot;
    if (!replay_measured(cgu, probe, occupancy, &u_tot, "unfused")) {
      ++failures;
      grxGraphDestroy(cgu.graph);
      grxGraphDestroy(cgf.graph);
      continue;
    }
    const bool u_ref_ok =
        compare_ref(c, b, stages, "unfused", false, tol, &checked_unfused);
    expect(u_ref_ok,
           "unfused block matches the PyTorch reference at every stage");
    if (u_ref_ok)
      std::printf("        %d stages within tolerance %.3g\n",
                  checked_unfused, tol);

    std::vector<std::vector<float>> unfused_snapshot;
    unfused_snapshot.reserve(stages.size());
    for (const StageRun& st : stages)
      unfused_snapshot.push_back(read_tensor(b, st.id));

    if (!replay_measured(cgf, probe, occupancy, &f_tot, "fused")) {
      ++failures;
      grxGraphDestroy(cgu.graph);
      grxGraphDestroy(cgf.graph);
      continue;
    }

    expect(compare_fused_bitwise(b, stages, unfused_snapshot),
           "fused block matches the unfused block bitwise at every "
           "observable stage");
    const bool f_ref_ok =
        compare_ref(c, b, stages, "fused", true, tol, &checked_fused);
    expect(f_ref_ok,
           "fused block matches the PyTorch reference at every observable "
           "stage");
    if (f_ref_ok)
      std::printf("        %d observable stages within tolerance %.3g\n",
                  checked_fused, tol);

    expect(u_tot.launches == cgu.launches && f_tot.launches == cgf.launches,
           "probes counted every recorded launch");
    expect(u_tot.maxLive <= occupancy && f_tot.maxLive <= occupancy,
           "probe regions stay within device occupancy");
    expect(f_tot.launches < u_tot.launches,
           "fused graph launches fewer kernels than the unfused block");
    report_metrics(u_tot, f_tot, cgu.copies, cgf.copies);
    if (g_mcycle_resets == 1)
      expect(f_tot.preamble < u_tot.preamble,
             "fused graph pays launch preamble fewer times");

    grxGraphDestroy(cgu.graph);
    grxGraphDestroy(cgf.graph);
  }

  if (ran_cases == 0) {
    std::printf("  FAIL  reference file had no cases\n");
    ++failures;
  }

  grxModuleUnload(proto.mod);
  grxdnnDestroy(dh);
  grxblasDestroy(bh);
  std::printf("\n%s (%d failure%s)\n", failures ? "FAILED" : "PASSED",
              failures, failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
