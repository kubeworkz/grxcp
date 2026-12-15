# GRXCP Documentation

## Design documents

- [GRXCP Architecture](designs/grxcp_architecture.md) — the specification:
  layer model, runtime API, compilation model, kernel ABI, memory model,
  multi-device model, libraries, tools, verification strategy
- [CUDA → GRXCP Mapping and Gap Register](designs/cuda_mapping.md) — the
  concept tables and the honest list of what does not work yet
- [Implementation Roadmap](designs/grxcp_roadmap.md) — phases 0–7 with exit
  gates, external dependencies, and the risk register
- [grx-sanitize](designs/grx_sanitize.md) — device memory checking: what it
  finds, what it cannot, and how outlined AddressSanitizer callbacks reach the
  allocator's own map
- [grx-prof](designs/grx_prof.md) — the kernel timeline and the performance
  counters, and why the host clock and device cycles are never mixed
- [Heterogeneous devices](designs/heterogeneous_devices.md) — **design, with
  one part built**: where the backend seam goes for the GRX930 NPU, why
  abstracting the driver is the wrong answer, and which of it can be gated
  before a c930 exists
- [PTA on the CPU](designs/pta_cpu_integration.md) — **design, mostly
  built**: a photonic tensor tile in the c930 NPU, emulation-only by decision;
  why the weight-stationary systolic array is already the right dataflow, the
  loop interchange that a microsecond weight-programming time forces, and how
  an analog device keeps a bitwise numerical gate instead of losing one
- [PTA on the GPU](designs/pta_gpu_integration.md) — **design, staged behind
  the CPU path except G1**: why the FEDP backend seam is the wrong place for a
  photonic engine and the right place for an analog-numerics study, where the
  engine actually goes, and the weight-residency-versus-warp-scheduling problem
  the GPU has and the CPU does not
- [TPA-QCN PTA review](designs/pta_tpaqcn_review.md) — **a review, nothing
  built**: the Tier-1 physics of `docs/GRX_AI_Photonics_PTA_TPA_QCN.md` run
  rather than read — why the effective-index model cannot express the
  birefringent phase matching the whole premise rests on, why the energy per
  activation is picojoules rather than attojoules (checked against the
  published TPA-QCN waveguide: hundreds as built), what far better than O-E-O
  would take and why an analog optoelectronic neuron is the real baseline, what
  removing the ADC does to noise accumulation, and the activation-stage
  experiment that answers it in the c930 emulator without any photonics
- [The GRXCP developer interface](designs/developer_interface.md) — **a
  proposal, not built**: who the developer is, why the 2776-cycle launch cost
  forces a graph-level ingestion rather than an eager backend, the bf16
  asymmetry between the GPU tensor unit and the c930, and what replaces the
  conformance number if we stop courting CUDA ports
- [grxcc](designs/grxcc.md) — the single-source driver: why it orchestrates
  rather than parses, where the two passes are cut, and exactly what a
  text-level rewriter cannot see
- [Adapting ZLUDA's approach](designs/zluda_investigation_plan.md) — **an
  investigation plan, one gate written and unrun**: what ZLUDA actually is (a
  PTX finalizer and a driver API, not a translator), which of its parts survive
  a change of target, the five things that decide whether the concept transfers
  to GRX-G100, and why the GRX930 and the PTA chiplet need the
  library-forwarding half rather than the compiler half
- [CUDA-X review and the ten verticals](designs/verticals.md) — **a proposal,
  no kit built**: the CUDA-X library families, ten software verticals for
  GRXCP, the fit table, and the one-page contract every kit must meet
- [Wake-word kit plan](designs/wake_word_kit.md) — **a plan with a measured M1
  and M2 built on the TCU**: the first vertical kit, its two models, benchmark,
  gates and evidence bundle
- [Batched Ising local-field kernel](designs/ising_local_field_kernel.md) — **a
  co-design proposal with the SIMT and tensor paths built**: quantized Ising
  math and precision, the GRXCP software plan, and the hardware requests placed
  in grxgpu
- [Graph-ingestion and fusion prototype](designs/graph_fusion_prototype.md) —
  **a prototype built and gated on simx and rtlsim**: the tensor graph, the
  three fusion rules, the launch-cycle estimate and measurements, and the gates

## Libraries

Each library's contract is stated at the top of its public header, which is the
document — the conventions that would be footnotes elsewhere are load-bearing
here, so they live where a caller cannot miss them.

- `include/grx/grxblas.h` — BLAS. **Column-major**, as cuBLAS is. Level 1, 2 and
  3, plus `grxblasGemmEx` on the tensor unit.
- `include/grx/grxdnn.h` — NN primitives. **Row-major**, as cuDNN is, and the
  header says so in capitals: two libraries in one platform with opposite
  conventions is a trap, and silently transposing one to match the other would
  give a ported model plausible numbers and wrong answers. v0 is softmax and
  layer norm, fp32, forward only.

Both ship precompiled device kernels and both load them from **one** image,
`grxlibs_kernels.vxbin`, built from `src/libs/kernels_all.cpp`. That is not
packaging convenience: an image is loaded where it was linked, and both
libraries link at the same address, so the device holds one of their modules at a
time. See `designs/cuda_mapping.md` 7.13 for what that costs and what it took to
make two libraries coexist in one process.

## Reports

- [Conformance](conformance.md) — what GRXCP implements against the tracked
  CUDA Runtime surface, what it refuses and why, and what is deliberately
  absent. Generated by `grx-conform --markdown`; do not hand-edit.

## Upstream references

GRXCP is built on documents owned by the other repositories. Read these
rather than re-deriving them here:

- `grxgpu/docs/designs/gpu_chip_design.md` — the G100 chip design and its
  CUDA-style integration table
- `grxgpu/docs/designs/command_processor.md` — the CP control plane and the
  runtime submit path (also the source of several GRXCP gap items)
- `grxgpu/docs/designs/vortex_runtime_api.md` — the `vortex2.h` shape lock
- `grxgpu/docs/designs/kernel_entry_and_dispatch.md` — `.vxbin` and the
  `VXSYMTAB` multi-entry footer
- `grxgpu/docs/designs/cta_clustering_and_dispatch.md` — KMU grid walk,
  fixed-stride LMEM slots, the occupancy formula GRXCP uses verbatim
- `grxgpu/docs/designs/tensor_core_wgmma_engine.md` — TCU / WGMMA
- `grxgpu/docs/designs/dxa_async_copy_multicast.md` — async copy / multicast
- `grx930/c930/doc/c930_architecture.md` — the GRX930 SoC and its NPU
