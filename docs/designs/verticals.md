# CUDA-X and the ten GRXCP verticals

**Status: a proposal. No vertical kit is built. The fit scores are judgement,
not measurements.** They name the engine and the gap that decides each one.

**Scope.** This page reviews how NVIDIA organises CUDA-X, proposes ten software
verticals for GRXCP, scores their fit against the GRX-G100, the GRX930 and the
PTA, and states the contract every vertical kit must meet. It adds no roadmap
phase. A phase waits for a kit to pass.

The argument is simple. Fabrication is expensive, so a chip must earn its place
across many software scenarios. A new scenario must therefore reuse the same
core and add a thin kit, not a new engine or a new library for every customer.

---

## 1. What CUDA-X is

CUDA-X is not a catalogue of hundreds of unrelated products. It is ten library
families, with many industry kits built on them. The families, checked on
2026-12-11 at
[NVIDIA's CUDA-X page](https://developer.nvidia.com/cuda/cuda-x-libraries):

| Family | Examples | What it provides |
|---|---|---|
| Math | cuBLAS, cuFFT, cuRAND, cuSOLVER, cuSPARSE, cuTENSOR, cuDSS, AmgX | Dense and sparse math |
| Deep learning | cuDNN, TensorRT, TensorRT-LLM, CUTLASS, FlashInfer | NN primitives and inference |
| Parallel algorithms | Thrust, CUB, cuda.compute, cuda.parallel | Sort, scan, reduce |
| Data processing | cuDF, cuML, cuGraph, cuVS, cuOpt, Morpheus, nvComp | Dataframes, ML, graphs, search |
| Image and video | CV-CUDA, NPP, DALI, nvImageCodec, cuCIM | Decode, preprocess, postprocess |
| Communication | NCCL, NVSHMEM, NIXL | Multi-GPU and multi-node |
| Scientific computing | cuEquivariance, cuLitho, cuEST, ALCHEMI | Chemistry, lithography, materials |
| Physics | Warp, PhysicsNeMo, Earth-2 | Simulation and weather |
| Quantum | cuQuantum, cuPQC, CUDA-Q QEC, CUDA-Q Solvers | Quantum simulation and control |
| Partner | OpenCV, FFmpeg, CuPy, MAGMA, ArrayFire | Third-party GPU libraries |

Below the families sits the market layer: Clara, MONAI, Parabricks and BioNeMo
for health; DRIVE for automotive; Isaac for robotics; Aerial and Sionna for
5G/6G; Earth-2 for weather; Morpheus for security; Omniverse for digital twins;
Metropolis for retail and vision. The count of industries is large. The count
of reusable libraries is about forty, and the same core serves every industry.

CUDA-Q is in that market layer, not in the math layer. It is NVIDIA's open
platform for quantum-GPU supercomputing: one program in Python or C++ that
drives QPUs and GPUs together. The GPU work underneath it is cuQuantum
simulation, CUDA-Q QEC and CUDA-Q Solvers. It is a good model of a domain SDK.
It is not a workload for G100. Statevector simulation wants fp64 and HBM-class
memory. GRXCP exposes no fp64 path, and rev A of the board plan settles GDDR6
for the GPU and leaves HBM to the Phase 2 module
([the board plan](board_program_plan.md), B2). Treat it as out of reach until a
measurement says otherwise.

## 2. What GRXCP should copy

Copy the structure, not the catalogue.

**One core.** The planned core is grxBLAS, grxDNN, grxFFT, grxSPARSE, grxRAND
and grx::par, over the runtime, tools and the device model. grxBLAS has a v1.
grxDNN v0 has softmax and layer norm, fp32, forward only. grxFFT, grxSPARSE,
grxRAND and grx::par are planned. Do not add a public library until a kit
proves it needs one; a kit that needs image resampling can own a private helper
before it earns a library.

**Thin kits.** A vertical kit is a model zoo, two reference pipelines, one
published benchmark, a conformance report, a porting note and a named owner. It
is not a library and it is not a demo. Ten kits share the same core, so the
tenth costs a fraction of the first.

**Graphs, not eager operators.** A launch costs 2776 cycles before it touches
an element, measured in
[the developer-interface proposal](developer_interface.md) §3. A kit that
issues one launch per operator is dead on arrival. Every kit ingests a graph:
ONNX, StableHLO, GGUF, a ROS 2 node graph. The framework keeps its fused
kernels; GRXCP supplies the primitives underneath.

**Engine honesty.** Each kit names the engine it uses and refuses work that
engine cannot do. There is no silent fallback. A GEMM on the PTA tile reports
`analogGemm`; a warp-shuffle emulation sets `warpShuffleIsEmulated`; a host
clock event clears `eventTimingIsDeviceSide`. A new emulation gets a new flag
before it gets a customer.

| Engine | Good for | Refuses |
|---|---|---|
| SIMT (G100) | fp32 control, FFT, sparse, pre/post processing | No fp64 path is documented |
| TCU (G100) | fp16 and bf16 matrix work; int8 where the build has it | fp32 GEMM; no fp64 path |
| NPU (c930) | int8 GEMM only, through grxblasGemmEx | Kernel launch, fp16, fp32 |
| PTA | int8 analog GEMM, weights resident on the tile | Anything else, and memory of its own |

**The constraints that decide fit.** These are the filters. A vertical that
cannot live with them is not a candidate.

- **Launch cost.** 2776 cycles before the first element. Small, frequent
  operators lose. Fuse, batch or ingest a graph.
- **Atomics.** This configuration has global atomics off
  ([the gap register](cuda_mapping.md) 7.16). Kits that scatter through
  `atomicAdd` wait for a hardware decision or use a serialised path.
- **Module residency.** A device holds one image per address today; the second
  module gate is written and unrun in
  [the ZLUDA investigation plan](zluda_investigation_plan.md). A kit that loads
  several vendor libraries in one process is blocked until that gate passes.
- **Warp width.** The width is a build choice: 32 in the flagship
  configuration, four in some GEMM benches. Kernels that assume 32 lanes must
  run only on a 32-wide build, or be refused.
- **Memory.** The architecture's memory model calls global memory HBM via L2
  ([the architecture](grxcp_architecture.md) §5). The board plan's rev A
  settles GDDR6 for the GPU and DDR5 for the CPU, with HBM left to the Phase 2
  module, and fixes no capacity ([the board plan](board_program_plan.md), B2).
  The board decides the ceiling. Every kit states the model size, the
  activation peak and the batch that fit, or it states that they do not.
- **FP64.** GRXCP's library surface is fp32, fp16, bf16 and int8. Whether the
  SIMT core executes scalar fp64 is not established in this tree; a kit that
  needs it must measure first.
- **Board I/O.** The current [board plan](board_program_plan.md) and
  [ICD](board_icd.md) specify the CPU–GPU and GPU–PTA links, power, clocks,
  resets and debug (JTAG and UART). They specify no camera, audio, RF or video
  codec interface. A kit that needs one adds it or partners.
- **Determinism.** Replay is a product feature. A kit that cannot reproduce its
  own output from the same input is not finished.

## 3. The fit table

Demand is the popularity of the scenario in the CUDA ecosystem. Fit is whether
the current or planned engines can run it without new silicon. Software today
is what exists in this tree, not what is designed. Effort is S, M or L for the
kit, not for the library behind it.

| # | Vertical | Demand | Silicon fit | Software today | Effort | Verdict |
|---|---|---|---|---|---|---|
| 1 | Edge vision and imaging | High | Strong: int8 NPU and PTA, fp16 TCU | Partial: grxDNN v0; conv planned | M | Start now |
| 2 | LLM and generative inference | High | Strong: TCU and grxBLAS; memory-bound | Partial: grxBLAS v1; attention planned | M | Start now |
| 3 | Audio and speech | Medium | Strong: int8 PTA, fp16 TCU | Partial: grxDNN v0; PTA emulator | S | Start now |
| 4 | Robotics and autonomy | High | Strong: deterministic runtime, vision, RISC-V SoC | Partial: runtime and tools; vision partial | L | Start now, pilot |
| 5 | Industrial automation and machine vision | High | Strong: same vision core | Partial: as 1; PLC protocols on CPU | M | Next |
| 6 | Signal, RF and 5G/6G | Medium | Strong: grxFFT and deterministic latency | Missing: grxFFT planned | M | Next |
| 7 | Medical imaging and life sciences | Medium | Medium: int8 imaging; regulation is the cost | Partial: vision planned; export untested | L | Partner |
| 8 | Scientific simulation and CAE | Medium | Medium: fp32 and bf16; no fp64 path | Missing: grxSPARSE planned | L | Partner |
| 9 | Data analytics and vector search | High | Weak: memory and atomics | Missing: grx::par planned | L | Watch |
| 10 | Quantum control and simulation | Low | Weak: simulation out of reach; control needs I/O | Missing: no control stack | L | Watch |

**Start with four: audio, vision, LLM, robotics.** They use all four engines
and all four hard constraints. Audio is the smallest and proves the PTA first.
Vision is the largest market and proves int8 at line rate. LLM forces the
memory question and the attention kernels. Robotics forces integration,
determinism and real-time behaviour. If these four run, the next six add a
library or a certification, not a new engine.

## 4. The ten kits

Each entry states the customer problem, the base it reuses, the first kit, the
gate and the risk that decides it.

### 1. Edge vision and imaging

**Problem.** Classify, detect or segment a camera or sensor stream at low
power, on a board a customer can buy.

**Base.** grxDNN for conv, pooling, softmax and layer norm; TCU fp16 for
transformer backbones; int8 on the NPU and the PTA. The board plan specifies
no codec, so decode on the host or with a partner block. A thin image helper
if the kit needs resize, crop and colour convert.

**First kit.** An ONNX Runtime runner with ResNet-50 and YOLOv8n in int8, on a
recorded stream. The runner reports the engine and the `analogGemm` state for
every graph node.

**Gate.** Top-1 and mAP against a CPU reference; int8 outputs exact; a line-rate
target on the developer board; a memory ceiling.

**Risk.** Conv2d is not built. ONNX Runtime has no GRXCP execution provider
today. The kit may need to own a runner before it owns a library. The board plan
specifies no camera interface; the first kit reads a recorded stream.

### 2. LLM and generative inference

**Problem.** Run a small model locally for chat, summarisation or retrieval, at
batch one, with a usable number of tokens per second.

**Base.** grxBLAS for GEMM and GEMV; attention, softmax and layer norm in
grxDNN; TCU fp16, bf16 and int8 where built; a KV cache in device memory.

**First kit.** A llama.cpp backend, or an ONNX Runtime GenAI runner, with one
0.5B model in int8. A 4-bit path is a new kernel and is not in the first kit.

**Gate.** Tokens per second and peak memory on a fixed prompt set; a stated ULP
bound against a CPU reference; no claim beyond the tested model and context.

**Risk.** Attention kernels are not built. The launch cost per token is real.
Memory may not fit a model that customers want.

### 3. Audio and speech

**Problem.** Always-on wake word, speech recognition, or noise suppression,
where the power budget matters more than the batch size.

**Base.** The PTA for a small int8 MLP: fixed weights, resident on the tile. The
TCU in fp16 for the DS-CNN: standard and pointwise convolutions are im2col plus
a fp16 GEMM, and a kit-owned SIMT kernel does depthwise. grxDNN v0 supplies
softmax and layer norm only, in fp32, forward. Features come from a host or
device FFT.

**First kit.** A small int8 MLP on the PTA as the analog proof, then the DS-CNN
topology of the MLPerf Tiny keyword-spotting reference in fp16 on the TCU. It is
not an MLPerf Tiny submission and makes no int8 claim. The PTA path is the first
real use of the analog tile: small weights, resident, reused many times.

**Gate.** The PTA golden file, bit for bit, as the analog gate requires; each
model within 1.0 point of its float reference; the fp16 GEMMs inside the model
card's ULP bound; p95 latency inside the hop; a power proxy on the board.

**Risk.** PTA programming time and drift. Calibration is part of the kit, not a
separate project. The DS-CNN needs a convolution path the kit owns. The board
plan specifies no audio I/O, so the kit needs an audio path added.

### 4. Robotics and autonomy

**Problem.** Perception, visual odometry, sensor fusion and control on a robot,
where a late answer is a wrong answer.

**Base.** The runtime, streams and events; vision for perception; grxFFT for
inertial and range processing; the RISC-V host for control. ROS 2 is not built;
the kit provides the bridge.

**First kit.** A ROS 2 perception and VIO pipeline on G100, replayed from a
recorded bag. The same bag runs twice and produces the same output.

**Gate.** Deadline and latency histogram on the developer board; identical
output on replay; the same result on simx and rtlsim.

**Risk.** Integration is the cost. The board plan specifies no hardware
timestamping or real-time I/O path, so the kit needs one added; that is a board
feature, not a software feature.

### 5. Industrial automation and machine vision

**Problem.** Inspect a part, measure a feature, or detect an anomaly on a line,
at line rate, for years.

**Base.** The vision core from kit 1. The CPU handles Modbus, OPC UA and the
PLC handshake; the GPU does not.

**First kit.** A defect segmentation pipeline with a fixed camera and a fixed
light, at line rate. The kit ships the model, the threshold and the reject
rule as one versioned package.

**Gate.** Recall and precision against a labelled set; latency; a 24-hour replay
with no drift in output.

**Risk.** Support and certification, not math. Industrial customers buy a
validated pipeline, not a framework.

### 6. Signal, RF and 5G/6G

**Problem.** Radar, software-defined radio, channel estimation or ultrasound,
where the FFT and the deadline are the workload.

**Base.** grxFFT for 1D, 2D and 3D transforms; SIMT fp32 for the rest; the
deterministic runtime for the deadline. The PTA is not a beamforming engine: it
is an int8 GEMM tile and refuses anything else.

**First kit.** An FFT and channel-estimation pipeline with a fixed-point and a
float path, compared stage by stage.

**Gate.** A stated ULP bound per stage, and bitwise where the reference is
integer; a deadline histogram; the same result on replay.

**Risk.** grxFFT is not built. The board plan specifies no RF front end and no
real-time I/O path, so a telecom customer needs both added.

### 7. Medical imaging and life sciences

**Problem.** Run an imaging model at the point of care, with a record of what
ran and why.

**Base.** The vision core; int8 inference; deterministic replay and an audit
log. Inference only. No training and no clinical claim.

**First kit.** One MONAI segmentation model exported to ONNX, with a fixed
preprocessing pipeline and a versioned model card.

**Gate.** Dice or the model's own metric against a CPU reference; identical
output on replay; a traceable model, threshold and input hash.

**Risk.** Regulation and data privacy. The software can be ready years before
the paperwork is. Partner with a clinical customer; do not build the market
alone.

### 8. Scientific simulation and CAE

**Problem.** Run a small physics model, a digital twin, or a materials screen
near the instrument instead of in a datacenter.

**Base.** SIMT fp32 and bf16; grxSPARSE for sparse solve; grxFFT for spectral
methods. GRXCP has no fp64 path. Rev A is GDDR6, not HBM, and the board plan
fixes no capacity; measure the ceiling.

**First kit.** One Warp or PhysicsNeMo model exported to ONNX or StableHLO, at
a size that fits the board, with a sparse solve beside it.

**Gate.** The framework's own CPU reference within a stated tolerance;
convergence on a fixed case; no fp64 claim anywhere.

**Risk.** These frameworks are CUDA-first. Export is the hard part, and the
result may lose the very kernels that made the model fast.

### 9. Data analytics and vector search

**Problem.** Retrieval, recommendations, graph queries or anomaly detection at
the edge, where the data is created.

**Base.** grx::par for sort, scan and reduce; grxSPARSE for sparse matrices.
Global atomics are off in this configuration. Rev A is GDDR6, not HBM, and the
board plan fixes no capacity; measure the ceiling before choosing a corpus.

**First kit.** Flat and IVF vector search over a fixed corpus, plus a BFS on a
graph that fits in memory. No dataframe compatibility.

**Gate.** Recall at k against a CPU reference; queries per second; a memory
ceiling; deterministic results.

**Risk.** The workloads that need this most also want HBM-class memory, which
rev A does not have, and atomics this configuration does not have. The CPU is a
strong competitor at this size.

### 10. Quantum control and simulation

**Problem.** Drive a QPU, or simulate a quantum circuit. These are two
different problems and only the first is near this platform.

**Base.** Real-time control on the GRX930, if a board gives it deterministic
I/O; the board plan specifies none. Simulation wants fp64 and HBM-class
memory. GRXCP has no fp64 path, and rev A is GDDR6, not HBM.

**First kit.** None. A study with a QPU partner comes first. The reusable lesson
from CUDA-Q is the shape of the PTA SDK: one API, a simulator, a calibration
model, a hardware partner, and an honest flag for what the hardware really did.

**Gate.** A partner with a QPU and a real-time I/O path, before any code.

**Risk.** No QPU, no demand, no fit. Keep it as a lesson, not a roadmap item.

## 5. The kit contract (one page)

A vertical kit is a product. It must ship every item below. If it cannot, it is
not a kit.

1. **Owner and status.** A named owner, a state (proposed, in build, gated),
   and the date of the last gate run.
2. **Customer problem.** One paragraph, one buyer, one use. Not "AI".
3. **Engine and capability.** SIMT, TCU, NPU or PTA; the capability bits it
   needs; the exact refusal when one is absent. No fallback.
4. **Input boundary.** ONNX, StableHLO, GGUF or a ROS 2 graph. A graph, not an
   eager loop. The 2776-cycle launch is why.
5. **Models.** Two or three, with licence, checksum and exact version. No
   private blobs and no model the licence forbids shipping.
6. **Pipelines.** One minimal (one image, one prompt) and one realistic
   (stream, batch or bag). Both run from the same command.
7. **Benchmark.** One published number, the method, the board and clock, and
   the variance. A number from another machine is not a benchmark.
8. **Numerical gate.** A CPU reference. Bitwise for int8; a stated ULP bound
   for float; the PTA golden file for analog. No tolerance added to answer a
   red run.
9. **Backend gate.** simx and rtlsim. The same result on both. A difference
   blocks the kit.
10. **Determinism gate.** The same input twice produces the same output, bit
    for bit where the gate is exact.
11. **Honesty gate.** Every emulation has its property flag. Every gap is in
    the gap register. No silent fallback. No "CUDA support" claim.
12. **Packaging.** Clean checkout, one command, a developer board, public
    dependencies. The kit runs without the build tree.
13. **Documentation.** A porting note, a limits page, and the list of what the
    kit refuses.
14. **Definition of done.** A customer runs the kit on a developer board and
    sees the published number. The gate has run on both backends. The owner
    signs the limits page.

**What a kit is not.** It is not a demo, a library, a model zoo alone, a
benchmark without a pipeline, or a CUDA compatibility claim. It is not a
promise that the next customer's model will run.

## 6. What not to build

- **Training at scale.** No NCCL and no multi-GPU fabric. This chip is an
  inference and edge device.
- **Finance and weather.** They want fp64 and HBM-class memory. GRXCP has no
  fp64 path, and rev A is GDDR6, not HBM.
- **Graphics, games and Omniverse.** No ray tracing or graphics stack. That is
  a new silicon and software programme, not a kit.
- **Video codecs.** No codec block is specified in the architecture or the
  board plan. Use the host or a partner block.
- **Full automotive qualification.** Start with robotics perception, not a
  DRIVE-style certified stack.
- **CUDA-Q simulation.** HBM-class memory; rev A is GDDR6. The useful lesson is
  the PTA SDK, not the workload.
- **A cuDF or cuML clone.** The library surface is large, and the board plan
  fixes no capacity; the CPU is a fair competitor at this size.

## 7. What would change this list

- A customer with a named workload and a board order.
- A memory measurement that fits, or does not fit, a 0.5B model.
- The global-atomics decision on G100.
- PTA calibration and drift data from a real kit.
- An ONNX Runtime execution provider or a llama.cpp backend that lands.
- A QPU partner with a real-time I/O path.
- A new engine bit, such as fp8 or atomics.

Until one of those arrives, this list is a filter, not a commitment.

## References

- [GRXCP architecture](grxcp_architecture.md) — layers, libraries, engines
- [CUDA to GRXCP mapping and gap register](cuda_mapping.md) — the gaps named here
- [Implementation roadmap](grxcp_roadmap.md) — phases and exit gates
- [The GRXCP developer interface](developer_interface.md) — the 2776-cycle launch
  and graph ingestion
- [Adapting ZLUDA's approach](zluda_investigation_plan.md) — module residency
- [Chip versus board strategy](chip_vs_board_strategy.md) — why the kit ships on
  a board
- [Board program plan](board_program_plan.md) — B2 memory, the board links, and
  the I/O the plan leaves open
- [Board ICD](board_icd.md) — the nine links, power, clocks, resets and debug
- [NVIDIA CUDA-X libraries](https://developer.nvidia.com/cuda/cuda-x-libraries)
  — the ten families, checked 2026-12-11
- [NVIDIA CUDA-Q](https://www.nvidia.com/en-us/solutions/quantum-computing/) —
  the quantum platform, checked 2026-12-11
