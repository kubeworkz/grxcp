# Graph-ingestion and fusion prototype for the transformer block

**Status: prototype built and gated on `simx` and `rtlsim`.** The prototype is
local to `tests/graph/` and does not change the public API, the shared
grxBLAS/grxDNN kernel image, or any performance baseline.

**Scope.** Build a small graph-ingestion path for the existing transformer
block, run it through existing grxBLAS and grxDNN primitives, rewrite the graph
with a fusion pass, and compare the fused graph with the unfused block. The
prototype has three parts:

- `tests/graph/block_fusion.cpp`: a POD tensor-graph IR, a block-graph builder,
  the fusion pass, capture/replay through the existing graph path in
  `src/runtime/graph.cpp` and `src/runtime/grx_graph.h`, correctness checks, and
  MCYCLE probing.
- `tests/graph/block_fusion_kernels.cpp` and
  `tests/graph/block_fusion_abi.h`: three prototype device kernels and their
  POD argument blocks. The kernels reuse the device helpers in
  `src/libs/grxdnn/kernels/dnn_device.h` and copy the GELU arithmetic from
  `src/libs/grxdnn/kernels/elementwise.cpp` so the fused result matches the
  unfused block bit for bit.
- `ci/run_real.sh`: the `graph_fusion` gate. It builds the prototype module in
  slot 1 beside the shared library image in slot 0.

The prototype block includes two device copies and the final residual. The
unfused path calls existing grxBLAS and grxDNN primitives. The fused path is a
second graph produced by one pass over the same IR. Both graphs use the same
buffers and the same replay path.

**Out of scope:** a public graph API, a general graph compiler, dynamic shapes,
multi-SM scheduling, a GEMM epilogue bias, non-causal attention changes,
changes to grxBLAS or grxDNN shipping kernels, and edits to
`ci/perf/baselines/`. The prototype is not wired into a production library.

## Fusion rules

The pass runs once over the graph and keeps the unfused graph for comparison.
It applies three rules in order.

### 1. Per-head bias runs become one batched launch

A run of consecutive `AddBias` nodes becomes one `AddBiasBatched` node when all
of these conditions hold:

- The nodes share the same input tensor, bias tensor, and output tensor.
- They have the same `rows`, `cols`, `ldx`, and `ldy`.
- The input and output offsets advance by one head slice
  (`rows * ldx` and `rows * ldy`) per node.
- The bias offset advances by `cols` per node.
- The run has at least two nodes.

The fused kernel `fusion_add_bias_batched` uses the block `y` dimension for the
batch and the batch strides in `fusion_bias_batched_args`. In the full block,
the QKV projections have three bias groups (Q, K, and V). At `H = 2`, each group
has two head bias nodes, so six QKV bias launches become three. At `H = 1`, no
group has a run of two and this rule does not fire.

This is not a GEMM epilogue fusion. The projections still write their GEMM
outputs, and the batched bias still reads and writes the projection tensors.

### 2. Bias followed by GELU becomes one launch

An `AddBias` node immediately followed by a `Gelu` node becomes one `GeluBias`
node when:

- The GELU input is the bias output, with the same tensor and offset.
- Both nodes have the same `rows` and `cols`.
- The bias output stride equals the GELU input stride.

The fused node does not materialize the intermediate bias result. The kernel
`fusion_gelu_bias` computes `x + bias` and then applies the same GELU arithmetic
as `grxdnnGeluForward` in one launch. It supports both exact and tanh modes; the
block reference uses the tanh mode. In the full block this fuses the MLP bias
and GELU pair and saves one launch.

### 3. Causal mask and softmax become one launch

The pass expands an `Attention` node only when its mask mode is causal. The
expansion uses the existing strided-batched GEMMs for the scores and the output,
with one new launch between them:

1. Scores GEMM: existing grxBLAS strided-batched GEMM for `Q K^T` with the
   `1 / sqrt(head_dim)` scale.
2. `CausalSoftmax`: new kernel `fusion_causal_softmax`. It applies the causal
   mask and computes the row softmax in place in one pass.
3. Output GEMM: existing grxBLAS strided-batched GEMM for `P V`.

The fused softmax sets future keys to zero, takes the row maximum over keys up
to the query, computes the exponentials with the same stable helper as
`src/libs/grxdnn/kernels/norm.cpp`, sums them, and normalizes the row. The
causal mask kernel in `src/libs/grxdnn/kernels/attn.cpp` is not changed.

Causal attention has four unfused launches (scores GEMM, mask, softmax, output
GEMM). The fused path has three launches and saves one launch per causal
attention block. Non-causal attention is left as one `Attention` node and keeps
its existing three-launch `grxdnnAttentionForward` path; it has no mask launch
to remove.

### Unchanged parts

The fusion pass does not change layer norms, GEMMs, the out-projection bias, the
residual adds, or the two device copies. The fused and unfused graphs record
the same two copies. The graph still records each launch in its probe region so
the gate can count launches and sum spans.

## Estimate

The full block has an exact launch count before and after fusion. The unfused
count is

```
unfused = 16 + 4 * H + causal
```

Here `4 * H` is the `H` out-projection GEMMs plus the `3 * H` per-head QKV bias
launches, and `causal` is 1 for causal attention and 0 otherwise. The fused
count removes `3 * (H - 1)` QKV bias launches, one bias+GELU launch, and one
causal mask launch:

```
fused = unfused - 3 * (H - 1) - 1 - causal
```

For the three reference cases this gives 20 to 19 launches at `H = 1`, 24 to 20
at `H = 2` non-causal, and 25 to 20 at `H = 2` causal.

The expected cycle saving comes from removing launch overhead. The existing
block profile in `developer_interface.md` measures a launch preamble of about
9418 cycles and a fixed in-span cost of about 2776 cycles per launch at
`S = 16`. Removing a launch should save one preamble and one fixed span cost,
minus any extra work inside a fused kernel.

The measured simx results confirm that estimate and show its limits:

| Shape | Launches | Span cycles | Preamble cycles | Block cycles | Saved block cycles |
|---|---:|---:|---:|---:|---:|
| S6 D8 H1 F32 | 20 -> 19 | 72465 -> 71626 | 137614 -> 132169 | 210079 -> 203795 | 6284 (3.0%) |
| S8 D16 H2 F64 non-causal | 24 -> 20 | 122044 -> 122563 | 148216 -> 142638 | 270260 -> 265201 | 5059 (1.9%) |
| S8 D16 H2 F64 causal | 25 -> 20 | 124533 -> 121900 | 160253 -> 142071 | 284786 -> 263971 | 20815 (7.3%) |

The non-causal `H = 2` case saves four launches but only 5059 block cycles. The
naive launch estimate is too high because the fused graph's average launch
preamble is higher (7131 cycles against 6175 cycles) and the batched bias span
adds 519 cycles. The causal case removes five launches and saves 20815 block
cycles, including 2633 span cycles. The `H = 1` case removes only the
bias+GELU launch and saves 6284 block cycles.

These are simx model cycles, not hardware performance. On rtlsim, MCYCLE does
not restart per launch, so the preamble is reported as `-1`. A full 20-plus
launch block takes many minutes per replay on RTL. The rtlsim gate therefore
measures a bounded fusion micrograph with one QKV-bias group, one bias+GELU
pair, and one causal attention block: 8 launches become 5, the span sum falls
from 15327 to 12826 cycles, and the fused output matches the unfused primitives
bitwise.

The prototype keeps the batched-bias route because it is self-contained and
changes no GEMM kernel. It removes three of the six QKV bias launches at
`H = 2`. A bias in the GEMM epilogue would remove all six and is worth more,
but the existing roadmap marks that as a wider change to the GEMM family and it
is not part of this prototype. The whole prototype is three device kernels,
one host gate, and one ABI header; it needs no public header change and no
baseline regeneration.

## Gates

The `graph_fusion` gate in `ci/run_real.sh` runs on both backends. It builds the
prototype module with `ci/build_kernel.sh --slot 1` and checks the following.

### Full-block gates on simx

The three cases come from `tests/libs/block_ref.bin`, generated by
`tests/libs/block_ref.py`. For each case:

- **Fusion rules fired.** Batched QKV bias groups and launch reduction match
  the shape; bias+GELU fuses once; mask+softmax fuses only when attention is
  causal.
- **Launch count and copies.** The unfused graph matches
  `16 + 4 * H + causal`. The fused graph matches the expected reduction. Both
  graphs keep two device copies.
- **Reference correctness.** The unfused block matches the PyTorch reference at
  all 12 stages within tolerance `2e-7 * (S + D + Dh + F)`. The fused block
  matches the PyTorch reference at the 11 observable stages. The fused block
  matches the unfused block bit for bit at those 11 stages; the pre-bias `f1`
  tensor is not observable because the fused GELU bias does not materialize it.
- **Probe checks.** Probe regions count every recorded launch and stay within
  device occupancy. The fused graph launches fewer kernels than the unfused
  block. When MCYCLE restarts per launch, the fused graph pays fewer preamble
  cycles.
- **MCYCLE calibration.** Four identical launches establish whether MCYCLE
  restarts per launch. The gate reports the launch preamble and whole-block
  cycles only when MCYCLE restarts (simx). On rtlsim it reports `-1` for
  preamble and block cycles and keeps the per-launch spans.

### Bounded gates on rtlsim

A full block replay costs many minutes on RTL because each launch has a large
fixed cost. The rtlsim gate runs a fusion micrograph on the block's own
primitives instead, and says this in its output:

- One QKV-bias group at `H = 2`: two `AddBias` launches become one
  `AddBiasBatched` launch.
- One bias+GELU pair: two launches become one `GeluBias` launch.
- One causal attention block: four launches become three.
- The micrograph has 8 launches unfused and 5 fused. The gate checks that the
  fused outputs match the unfused primitives bitwise at `Q`, `Act`, and `A`
  (128 floats, 0 differences) and reports the span sum for both paths.
- The gate also checks that MCYCLE is calibrated (cumulative on rtlsim), so the
  preamble is reported as `-1` rather than invented.

The simx sweep runs all three full-block cases and reports 0 failures. The
rtlsim gate runs the bounded micrograph and the `grxdnn` prerequisite and
reports 0 failures. No perf baseline moves because the prototype module and
kernels stay outside the shared library image and `ci/perf/baselines/`.
