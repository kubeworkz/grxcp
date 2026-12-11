# Adapting ZLUDA's approach to GRXCP

**Status: an investigation plan, and an argument about what to measure first.**
Nothing here has run on a device: Z1's two-module gate is written and unrun,
and everything else is design. A Z1 result was read from source on
2026-11-20 — per-module link bases suffice, and the rebase-in-loader answer
is off the critical path — but the gate remains unexecuted (section 7).

**Upstream state checked 2026-12-11.** ZLUDA v6 is the stable release (June
2026) and previews continue (v7-preview.21, 11 November 2026); the project is
no longer commercially funded. The crate layout and the AMD-shaped emitter in
section 2(a) were read from `master` on that date.

Every figure is either measured in this project and cited to the document that
measured it, or marked as an estimate. The recommendation is separable from the
arithmetic: if section 4's blockers turn out not to bite, the ordering in
section 7 should change.

**Question this answers.** Can GRXCP adopt ZLUDA's approach so that CUDA
*binaries* — not CUDA source — run on GRX-G100, and what does that mean for the
GRX930 and the PTA chiplet?

---

## 1. What ZLUDA is, precisely, because the interesting part is what it is not

ZLUDA is not a translator and not a wrapper. It is a **from-scratch
implementation of the CUDA driver API** — `libcuda.so` on Linux, `nvcuda.dll` on
Windows — that plays the role NVIDIA's driver plays, including the part of that
role that compiles.

That last part is the whole idea:

| NVIDIA's driver | ZLUDA's equivalent |
|---|---|
| Receives a fatbin at `cuModuleLoadData`, extracts PTX, JITs it to SASS for the installed part | Receives the same fatbin, extracts the same PTX, compiles it to RDNA for the installed part |
| `cuLaunchKernel` → SASS launch | `cuLaunchKernel` → the vendor runtime's launch |
| `cudaMalloc`, streams, events, graphs | the vendor runtime's equivalents |

So the load-bearing component is a **PTX finalizer**: a hand-written PTX parser,
a strongly typed IR, a set of lowering passes, and a backend. In ZLUDA that
backend is LLVM's AMDGPU target, fed through ROCm; since late 2025 the project
ships its own LLVM because it needed passes AMD does not carry.

Facts about it that matter to us, kept short:

- **Interception points.** Linux: `LD_LIBRARY_PATH` supplying a `libcuda.so`,
  or an `LD_AUDIT` module for applications that hard-code the CUDA path via
  `DT_RPATH` (PyTorch does). Windows: Microsoft Detours payloads, or a launcher.
- **It does not ship `cudart`.** NVIDIA's own CUDA runtime sits on top of it.
  The driver API is the contract; the runtime API is somebody else's binary.
- **Libraries are forwarded, not reimplemented.** cuBLAS→rocBLAS,
  cuBLASLt→hipBLASLt, cuSPARSE→rocSPARSE, cuDNN 8/9→MIOpen, cuFFT→hipFFT.
  Coverage is explicitly partial and the project says so. It works there
  because a CUDA stack is still in the process — ZLUDA's driver shim below,
  NVIDIA's cudart above — to allocate and create streams; it is not a pattern
  that survives their absence, which is why section 5's Z-B serves a source
  port and not an unmodified binary.
- **It ships a tracing shim** that logs every CUDA call and dumps every module
  it is handed, plus an offline compiler (`zoc`) shaped like `ptxas`.
- **Its hardware floor is a warning to us.** RX 5000 and newer only, and the
  reason given is wavefront width: pre-RDNA parts used wave64, and the whole
  lowering assumes a 32-wide execution unit.
- **Dual licensed Apache-2.0 / MIT**, which is compatible with this repository's
  Apache-2.0 `LICENSE`.
- **No longer commercially funded.** Stable v6 in June 2026, continuous
  previews after it — v7-preview.21 (11 November 2026) was the latest when this
  was checked on 11 December 2026 — with priorities now set by author interest.

---

## 2. Why the idea is plausible here specifically

Three observations, in increasing order of how much they are worth.

**(a) The front end stops at LLVM IR, but that IR is already AMD-shaped.**
`ptx::to_llvm_module` is a real boundary: the parser and the normalization
passes are largely target-independent Rust, and they run in a fixed order
before `llvm::emit::run` is called. That separation is the opening — a new
backend can consume the same `Directive2` / `Statement` stream. What is not
target-independent is the emitter behind the boundary:
`ptx/src/pass/llvm/emit.rs` hard-codes the AMDGPU address spaces, emits
`llvm.amdgcn.*` intrinsics (`rsq`, `rcp`, `exp2`, `s.setreg`, the wavefront
attributes), and links `ptx/lib/zluda_ptx_impl.cpp` — 74 KB of HIP C++ built
for `gfx1030` and full of `__builtin_amdgcn_*`. So the reusable part is the
parser and most of the passes, not the finalizer as shipped; we would own a
new emitter and a new helper library that lower onto the intrinsics VOLT
already emits. That is still smaller than writing a PTX front end from
scratch — the parser is the expensive part — but it is larger than "swap the
backend", and the estimates in section 5 and section 7 predate this check.

**(b) The destination is already proven reachable from CUDA-shaped source.**
VOLT compiles `__global__`, thread/block indices, `__syncthreads`, the warp
primitives, wmma fragments and divergence to this ISA today, and the roadmap
records kernels running on `simx` and `rtlsim`. So the hardware can execute what
CUDA means. What is unknown is whether it can be reached from *post-optimization
PTX* as well as from *structured source*, and that is one question, not twenty.

**(c) Vortex's execution model has the same shape as the one ZLUDA already
targets.** ZLUDA lowers PTX's per-thread predication onto an explicit EXEC mask
with scalar branches — that is why wave64 broke it. GRX-G100 also has an
explicit thread mask and an explicit reconvergence stack (`PRED`, `SPLIT`,
`JOIN`, `TMC`, with `vx_split`/`vx_join`/`vx_pred` as the intrinsics). This is a
structural resemblance, not a coincidence, and it is the reason the hardest part
of ZLUDA's job is at least the *same* hardest part here rather than a new one.

Note what (a)–(c) do **not** say. They do not say it will work quickly, and they
say nothing at all about performance, which is where section 4's last blocker
lives.

---

## 3. What transfers, and what is rebuilt

ZLUDA's crates, in the disposition we would give them. (Paths are relative to
ZLUDA's repository, not to this tree.)

| Component | Disposition | Why |
|---|---|---|
| `ptx_parser` | **reuse** | Hand-written, tolerant of real-world PTX. This is the part that is expensive to write and worthless to rewrite. |
| `ptx` (normalization passes) | **reuse, with a new emitter** | The passes from `normalize_identifiers` through `replace_instructions_with_functions` are PTX-level. `pass::llvm::emit` is not: it hard-codes AMDGPU address spaces and `llvm.amdgcn.*` intrinsics. |
| `ptx/lib/zluda_ptx_impl.cpp` | **replace** | 74 KB of HIP/AMDGPU C++ (`__builtin_amdgcn_*`, `__ockl_*`) built for `gfx1030`. A VOLT-targeted helper library is the new work, and it is where the warp, barrier and special-register semantics land. |
| `cuda_types` | **reuse** | CUDA ABI structs and fatbin parsing — the fatbin magic and per-file headers are how modules get extracted at all. |
| `zluda_trace` | **reuse as instrument** | Our cheapest way to census what a workload actually needs. Section 7's Z0 rests on it. |
| `ptxas` (`zoc`) | **reuse as shape** | An offline PTX compiler with a CLI is what `grxptx` would be; its argument surface is a usable spec. |
| `zluda_precompile` | **reuse as shape** | Walks a directory, finds `.nv_fatbin` in ELF and PE files, and compiles every module through `cuModuleLoadData`. Z-D's scan and fatbin extraction are the same shape; the compile step is ours. |
| `compiler`, `llvm_zluda` | **replace** | AMDGPU target and ZLUDA's bundled LLVM fork. Ours is VOLT's LLVM and the RISC-V SIMT backend. |
| `zluda` runtime | **replace** | HIP underneath. Ours is `vortex2.h`, which the architecture already calls the driver layer. |
| `zluda_blas`, `zluda_dnn`, `zluda_fft`, `zluda_sparse` | **replace** | Forward to grxBLAS / grxDNN / grxFFT instead of rocBLAS / MIOpen / hipFFT. |
| `instruction_mode_to_global_mode` (a compiler pass, not a crate) | **reimplement the idea** | PTX carries rounding and denormal modes per instruction; our ISA carries them in a global `fcsr`. Same problem class, different instruction set. ZLUDA solved it with a graph-colouring/LP formulation because it was 60% of compile time on large inputs. Read it before reinventing it. |
| `dark_api`, `cuGetExportTable` tables | **avoid** | Undocumented NVIDIA interfaces. ZLUDA reaches some calls through them; no shipped path here does, Z-C included (section 8). |

The pattern in that table is the plan's shape: **keep the parts that read
NVIDIA's format, rebuild the parts that talk to hardware.**

Our version will be written in **Rust**, as ZLUDA is. That follows from the
table rather than from taste: the parts worth reusing are Rust crates, so the
port can keep them in their own language and replace only the crates that talk
to hardware, behind the boundary the table already draws.

One build consequence follows: cargo joins the prerequisites beside the C/C++
toolchain that `ci/build_mock.sh` already assumes, since the reused crates are
built by it.

---

## 4. Five things that decide it

Ordered by cost of finding out, not by severity.

### 4.1 One device module at a time — cuda_mapping.md 7.13

Every `.vxbin` links at the same fixed load address, so a second module fails
with an address overlap. This project already hit it *inside one library* — it is
why `src/libs/kernels_all.cpp` exists — and then again between two libraries in a
single transformer layer.

**This is the blocker to check first, because it is fatal to the use case rather
than to the translation.** A CUDA application of any size holds several modules
open; a framework holds many. If only one image can be resident, no amount of PTX
quality makes a framework run, and the whole route is dead for a reason that has
nothing to do with ZLUDA. It is also the cheapest to investigate: the question is
whether the image can be linked relocatable or rebased by the loader, and it can
be answered without touching PTX at all.

### 4.2 Atomics — cuda_mapping.md 7.16

PTX is full of `atom` and `red`. This configuration has `VX_CFG_EXT_A_ENABLED`
off, and the simulator aborts without a word on any AMO — the same trap that
already killed `grx-sanitize`'s first draft. Real CUDA kernels use `atomicAdd` for
histograms, reductions, splat and every last-writer pattern.

This needs a decision from the GRX-G100 side (build the A extension, or lower
atomics through a lock or a serialised path) rather than a GRXCP workaround.
Until it is decided, the honest scope of a PTX port is "kernels without atomics",
which is a small and unrepresentative set.

### 4.3 Divergence reconstructed from unstructured PTX — the real research risk

This project already has the cautionary case, and it is worth reading in full
before starting: **7.27**. Adding one `uint64_t` and one conditional load to
`sgemm_4x4`'s epilogue made VOLT emit **zero** `vx_split`/`vx_join` for that
instantiation — 22 reconvergence pairs to none — and the kernel silently produced
nothing. No diagnostic at any warning level. It was found by counting
instructions in the emitted binary, not by reading source.

VOLT starts from *structured* source with `__syncthreads` and uniform branches.
PTX is what an optimizing compiler left behind: gotos, `select`-formed code, early
returns, and predication flattened across basic blocks. Reconstructing a
reconvergence stack from that is strictly harder than the case that already went
wrong here once.

**What makes this tractable rather than hopeless** is that ZLUDA had to solve the
same problem against an explicit-mask machine, and its answers are readable. What
makes it the schedule risk is that no amount of reading tells us whether the
answer survives our instruction set — only a kernel with an early return, a nested
divergent loop, and a divergent `__syncthreads` does.

### 4.4 Tensor fragment shapes, and the second-CTA deadlock — 7.9, 7.12

PTX fixes `wmma` fragments at 16x16x16 (and 32x8x16, 8x32x16). The G100 tile is
*derived* from the build — 8x4x8 for fp16-in/fp32-out in the configuration this
project develops against. There is no honest way to make a PTX fragment be a
smaller tile: it needs legalisation into several tiles plus the shuffles between
them, or an outright refusal. And 7.12 means the tensor unit deadlocks on a
second CTA under `simx` today, which any real `mma`-using kernel would hit
immediately.

Library-level forwarding (section 5, Z-B) sidesteps all of this for BLAS calls,
which is most of a transformer's tensor work. Kernel-level `mma` in PTX does not.

### 4.5 The two that are cheap to state and would otherwise be discovered late

- **Warp width is derived from the build.** 32 in the flagship configuration,
  four in the configuration the GEMM benches run. PTX is written against 32
  lanes: `__shfl_*`, `__ballot_sync`, and every occupancy assumption in a kernel.
  This is the same class of assumption that put ZLUDA's hardware floor at RX
  5000, and we would hit it from the other side.
- **The launch preamble is 51.4% of a transformer block** — 280469 of 545608
  cycles at S=16, H=2, measured in
  [the developer-interface proposal](developer_interface.md) §3. This is not a
  translation problem. It is what happens to *any* eager, operator-per-launch
  caller on this machine, and it bounds what binary compatibility can buy
  regardless of how good the compiler is.

---

## 5. Four integration points, ranked by cost against payoff

| | What it is | Serves | Cost (est.) | Depends on |
|---|---|---|---|---|
| **Z-A** | A PTX front end in the module loader: `grxModuleLoadData` accepts PTX text or a fatbin, and the Rust front end compiles whichever it is through PTX→LLVM→Vortex to a `.vxbin`, cached. The architecture's fatbin already reserves a kind for a JIT fallback. | Kernels whose PTX we are handed | 2–3 months (lower bound) | 4.1, 4.2 |
| **Z-B** | Library-level forwarding only: a cuBLAS-shaped entry point over grxBLAS, linked by a source port. No PTX at all. | A ported framework's hot path; the GRX930's and PTA's int8 GEMM | 3–6 weeks | nothing |
| **Z-C** | A full driver shim — `libcuda.so` replacement so an unmodified binary runs, within the surface it can export without the Dark API (§8), which no other step claims. | The whole CUDA ecosystem | 12+ months, and the entry points ZLUDA reaches through the Dark API are refused (§8) | Z-A, plus graphs, textures, IPC, MPS |
| **Z-D** | An offline AOT converter (`grxptx`) shipped as a tool, not a runtime path. | Build-time conversion, determinism, no JIT in the product | 1–2 months after Z-A | Z-A |

**Recommendation: Z-B now, Z-A next, Z-C only if both land.** Z-B is worth
starting this week because its payoff is independent of the PTX question
entirely — it is the same work the PTA path needs, and it is the shape ZLUDA
itself uses for the libraries it does not want to reimplement, minus the CUDA
stack it relies on underneath. Z-A is the experiment that answers whether the
concept transfers. Z-C is the thing the word "ZLUDA" usually means, and it is
the last thing to attempt, not the first.

Z-A's estimate in the table predates the emitter check in section 2(a): it
assumes the parser and normalization passes are reused, and it does not include
a new emitter and helper library. Treat 2–3 months as a lower bound.

Note Z-D separately: for a platform whose selling point is determinism and
replayability, an AOT converter is arguably a *better* product than a JIT, and it
avoids putting an NVIDIA-format parser in the runtime's load path. It is also the
only one of the four that fits `grxcc`'s build-time shape: a `grxptx` stage the
driver can call, rather than a new runtime path. ZLUDA's `zluda_precompile` is
the pattern to copy — it walks a directory, finds `.nv_fatbin` in ELF and PE
files, and compiles every module it finds; it drives the driver shim, so the scan
is reusable as a design and not as code.

### 5.1 What Z-A's Rust front end needs from the C++ loader

The front end is a Rust `staticlib` linked into `libgrxrt`, not a cdylib loaded
at run time: the loader already owns the device and the module's lifetime, and a
second shared object would add an install step and a version skew for no
benefit. A small `extern "C"` surface crosses per load — compile, taking the
image bytes, PTX text or a fatbin, and writing the `.vxbin` through
out-parameters the way the rest of the C API returns results, and a free for
the buffer it hands back, since the allocator that made a buffer must be the
one that releases it. Only C types cross: no Rust `enum`, `String` or slice,
no C++ type reaches Rust, and any struct the boundary ever needs is a POD in
`include/grx/grx_abi.h` with the others.

The loader does not extract anything first: PTX text crosses as itself, and a
fatbin is parsed on the Rust side, which is what the `cuda_types` reuse in
section 3 is for.

Errors are mapped at the boundary, by name, not passed through as opaque codes:

- a PTX construct the finalizer does not implement is `grxErrorNotSupported` —
  the same answer `grxLaunchKernel` gives for an absent feature, and the reason
  a missing instruction must never be lowered into something plausible;
- bytes that are not a well-formed image are `grxErrorInvalidKernelImage`;
- an allocation failure is `grxErrorMemoryAllocation`;
- anything the front end believes is its own bug is `grxErrorUnknown`, with the
  failing stage (parse, legalise, emit) on stderr. It still returns: a wrong
  answer is bad, and a process that dies is worse.

The cache belongs to the loader, not to Rust. The loader already keys module
identity, owns the buffer the module points at, and knows when the device or the
driver changed; a cache inside the front end would outlive both. The front end
holds no global state, so the loader's existing module lock stays the only lock
and the entry point is reentrant.

A panic must not unwind into the C caller. The entry point wraps its body in
`catch_unwind` and reports a panic as `grxErrorUnknown`, so this crate's panic
strategy stays `unwind`; with `panic = "abort"`, one malformed PTX would take
the host process with it.

### 5.2 How the Rust compiler crate reaches VOLT's LLVM

Two ways, and they are not interchangeable between Z-A and Z-D.

**Linked against VOLT's LLVM** (`llvm-sys`) is what Z-A needs: the loader runs
in the user's process, and a JIT that shells out would make the device
toolchain a runtime dependency of every CUDA application. Four constraints
follow. `llvm-sys` is locked to one LLVM major.minor, so the crate tracks the
LLVM inside the llvm-vortex bundle that `ci/install_toolchain.sh` installs —
a bundle pinned upstream by TOOLCHAIN_REV, not a version this repo names. It
must be that fork rather than a stock LLVM of the same version, because VOLT's
RISC-V target carries work upstream does not. And only one LLVM may be linked
into the process: a second copy is a symbol collision rather than a version
skew — an `LLVMContext` from one is not the other's, and the command-line
registry is global. The fork also has to ship a C API to link against; a
toolchain built without one makes this option unavailable rather than awkward.

**Where the version comes from.** The pin this repository can read is the
bundle revision: `ci/install_toolchain.sh` takes `--rev`, and otherwise prefers
`TOOLCHAIN_REV` from the GRX-G100 checkout's VERSION file, falling back to
v3.0. That names the toolchain, not the LLVM inside it, so the LLVM major.minor
comes from the installed tree — llvm-config --version, or clang --version when
the bundle ships no llvm-config — and the crate's `llvm-sys` feature is set
from what it reports. Cargo resolves that feature before a build script could
ask, so the workspace records the major it was measured against beside its
Cargo.lock, with the TOOLCHAIN_REV it came from, and the build fails on a
mismatch naming both versions rather than as a link error from `llvm-sys`.

**Invoking VOLT as a subprocess** — emit IR, call the driver — has no ABI
coupling and is the right shape for `grxptx`, a build-time tool that may
assume the toolchain is installed. It is the precedent the tree already has:
`grxcc` shells out to clang rather than linking it. The constraint moves
rather than disappears: the driver's CLI, the target triple and CPU string,
and the IR version become the contract, and none of that can serve Z-A without
installing a compiler on every user's machine.

### 5.3 What Z-B ships

A Rust cdylib sonamed libcublas.so.12, with an unversioned libcublas.so beside
it for link lines. The soname is what the port's own binary records in
DT_NEEDED, and what the loader looks for afterwards; Cargo sets none, so the
build passes one. A port whose link line asks for the CUDA 11 name (some build
systems pin it) needs libcublas.so.11 beside it; that is the same source, built
again.

The exports are the classic cuBLAS entry points, in two groups: those with a
grxBLAS call behind them, and those without, which the shim answers itself. The
first group:

| cuBLAS export | grxBLAS call |
|---|---|
| cublasCreate_v2, cublasDestroy_v2 | grxblasCreate, grxblasDestroy |
| cublasSetStream_v2, cublasGetStream_v2 | grxblasSetStream, grxblasGetStream |
| cublasSgemm_v2 | grxblasSgemm |
| cublasSgemmStridedBatched | grxblasSgemmStridedBatched |
| cublasGemmEx | grxblasSgemm or grxblasGemmEx, by type |
| cublasSgemv_v2, cublasSaxpy_v2, cublasSscal_v2 | grxblasSgemv, grxblasSaxpy, grxblasSscal |

cublasGemmEx is the one that does not map one-to-one. grxblasGemmEx accepts
two pairings, and on which device each one runs is not the caller's choice.
fp16 in with fp32 out belongs to the GPU's tensor unit; the NPU and the PTA
tile have no engine for it, and the routing step answers none for it, so the
call is refused before the type check is ever reached. int8 in with int32 out
is the tensor unit's only where it was built for int8, and otherwise the NPU's
and the PTA tile's, which grxBLAS routes int8 to and nothing else. The fp32
pairing is grxblasSgemm's job. So the shim routes by the types it is given and
returns NOT_SUPPORTED for a pairing neither can do — bf16 among them, which
grxBLAS has no path for at all.

Both sides are column-major with the same operation codes, so op(A) crosses
unchanged; conjugate transpose becomes transpose, which is what it means for
real data. The two status enums are not numerically equal — grxBLAS
ALLOC_FAILED is 2 where cuBLAS is 3 — so the shim translates rather than
casts. It links libgrxblas.so, which links libgrxrt.

The second group is the shim's own: cublasGetVersion_v2 reports the version of
the artifact it is in (12.x on the .12 build, 11.x on .11, so a .11 build does
not advertise the .12 surface), cublasGetStatusString returns the shim's
strings, cublasSetPointerMode takes HOST and returns NOT_SUPPORTED for DEVICE
because grxBLAS reads scalars from host memory, and cublasSetWorkspace_v2 only
refuses.

libcublasLt is a second library, not shipped at all — the Lt surface belongs
with Z-C, if it is built — so an absent soname fails at load naming it, which
is the honest failure.

The surface is a checked-in symbol list, compared exactly against the
library's dynamic symbols, so a symbol cannot be added or dropped without the
list moving with it. A symbol list is not a numerical gate, though. Each
forwarded call runs twice on the same inputs — once through the shim, once
against grxBLAS directly — and the output buffers must match bitwise: the shim
may change the ABI and nothing else, and a swapped leading dimension or a
misread transposition would pass a ULP bound while moving every element, so
the comparison is memcmp rather than a tolerance. The statuses get their own
test, since the two enums disagree exactly where it matters: every failing
call is forced and its code checked against cuBLAS's, and the shim's status
table must be total over grxblasStatus_t, with nothing outside it ever
returned. The shim's own answers get a test too: cublasGetVersion_v2
must report the major of the artifact it is in, so a .11 build cannot pass
while reporting 12, and cublasGetStatusString must return a string for every
status the shim can return. All three run on simx and rtlsim, as every
conformance test here does.

What this does not buy is an unmodified CUDA binary. Z-B's streams are
grxStream_t, and there is no cudart here to have made the cudaStream_t one
holds; the runtime surface a port uses is `grx_cuda_compat.h`, which renames at
compile time. Nothing in the tree declares the cublas names, so Z-B ships a
cublas_v2.h of its own for the include path: the cuBLAS types and enumerators,
and a prototype for every symbol the library defines, so a call to anything
else fails at link, naming it. The alternative, the port bringing NVIDIA's
header, puts the toolkit back in a build that has none and declares calls this
shim does not export. Z-B therefore serves a source port that keeps its cublas
calls and links this library, not a binary drop-in — that is Z-C's job.

---

## 6. Per chip: G100, GRX930, PTA

The three are not the same question, and treating them as one is the easiest way
to waste a quarter.

**GRX-G100 — the only PTX target.** It is the only device with a programmable
SIMT pipeline (architecture §6: `GRX_CAP_KERNEL_LAUNCH`), so it is the only place
a PTX finalizer means anything. The PTX parts of sections 4 and 5 apply here
and only here; the forwarding does not — it reaches all three chips, which is
what the next two paragraphs are about.

**GRX930 — not a PTX target, and it should not be made one.** The c930 NPU has
no programmable pipeline and refuses kernel launch by design; its entry point is
`grxblasGemmEx`, not a kernel ABI. Two real roles instead:

1. **It is the host.** `libgrxrt` has to build and run natively on riscv64, and
   anything ZLUDA-shaped inherits that. The Linux interception story is the
   relevant precedent: `LD_LIBRARY_PATH` for a well-behaved application,
   `LD_AUDIT` for one that hard-codes its library path. On a GRX930 host there is
   no NVIDIA runtime to sit under us, so this only matters for cross-development
   from an x86 workstation.
2. **Its int8 GEMM is reached by Z-B, not by PTX.** A ported program's
   cublasGemmEx with int8 operands is the pairing grxBLAS routes to the NPU;
   an Sgemm call is the SIMT kernel and does not consult that decision, so fp32
   and fp16 work does not reach this chip through the shim. The routing
   already exists in the design; forwarding is the only new part.

**PTA chiplet — the place the ZLUDA pattern fits best, precisely because it is
the least like a GPU.** The chiplet has no memory of its own and no kernel
launch (architecture §6): its operands are the parent GPU's, `analogGemm`
reports what the tile is currently set to, and the tile is the only engine a
PTA device has. There is nothing for PTX to compile. What there *is* is exactly
the pattern ZLUDA uses for cuBLAS: a caller written against one vendor's
library, answered by another device's engine. Through Z-B the reachable part is
narrow: grxBLAS routes to the tile only for int8, so a forwarded fp32 or fp16
call is refused rather than run somewhere else — no quiet fallback to the
parent GPU.

Two things that forwarding must carry, and neither is optional:

- **`analogGemm` on every path**, re-read rather than cached, because it describes
  what the device is *set to* rather than what it *is* (AGENTS.md §3). A cuBLAS
  caller that gets an analog answer has to be able to find out.
- **A refusal, not a quiet fallback**, for shapes or types the tile cannot take —
  the same rule as `grxLaunchKernel` on the NPU returning
  `grxErrorNotSupported` rather than degrading.

**Z-C is not in that split.** The driver shim is host-side: it replaces
`libcuda.so` on whatever host runs the application and reaches whichever
device the application selects. The only chip-specific part is its kernel
path, which is the G100 PTX front end above; the rest — graphs, textures, IPC,
MPS — are driver-level interfaces that name no particular chip.

---

## 7. The investigation, in five steps that can each fail

Effort figures are estimates for one senior engineer, and they are there to be
argued with.

### Z0 — Census the demand, without needing an AMD GPU (≈1 week)

The usual way to use ZLUDA's trace shim needs hardware we do not have. The useful
half does not: a fatbin is a file, and the PTX inside it can be extracted
statically — ZLUDA's `cuda_types` crate parses the container, and
`cuobjdump -ptx` does the same from the CUDA toolkit. So the census is an
offline exercise.

Take three workloads: one framework model (a small llama.cpp or PyTorch build),
one closed-source CUDA application, and one hand-written sample as a control.
For each, produce a measured table:

- driver-API entry points actually used, and how many modules are loaded per
  process
- PTX instruction census: `atom`/`red`, `mma`/`wmma` shapes, `shfl`/`vote`,
  `ld.const`, `printf`, `tex`
- PTX ISA version and compute capability the fatbin was built for

**Exit gate.** The table exists, and names the top five blockers with counts
rather than adjectives. **Kill criterion.** If `atom`/`red` density is
unavoidable across all three *and* 4.2 stays undecided, stop — the route is
blocked on a hardware decision, not on us.

**First result, 2026-12-11 — llama.cpp b13146, Linux CUDA 13.5.** The census
tool is `tools/ptx_census.py`; it accepts a CUDA executable or shared library
(ELF or PE), a `.fatbin`, a raw `.ptx`, a `.zip`/`.whl`, or a directory of them.
It decompresses deflate and zstd images and reports cubin images separately,
because a cubin-only kernel has no PTX to count; `--sass` adds the disassembled
counts. On Python older than 3.14 it uses the `zstandard` package, `pyzstd`, or
the `zstd` command; if none is present it prints
`python -m pip install zstandard` rather than silently reporting the image as
uncensused. `--self-test` decodes a fixed zstd-compressed PTX frame inside a
fatbin and checks its atom and shfl counts with the stdlib back end disabled,
so the older-Python path is tested on every run. `--trace` adds the one number
a static scan cannot: module loads per process, from `cuModuleLoad*` and
`cuLibraryLoad*` lines. `--sass` reads a `cuobjdump` or `nvdisasm` dump and
counts it per function; `--top N` prints the largest functions.

| workload | images | PTX kernels | PTX instr | atom | red | mma | wmma | shfl | vote | ld.const | tex |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp b13146 `libggml-cuda.so`, CUDA 13.5 | 153 fatbins, 459 PTX | 24,771 | 28,034,397 | 1,141 | 0 | 755,816 | 0 | 237,138 | 2,424 | 0 | 0 |
| `tests/cuda_samples` 04+11, NVRTC sm_75 | 1 PTX | 2 | 61 | 1 | 0 | 0 | 0 | 1 | 0 | 0 | 0 |
| WMMA control, NVRTC sm_75 | 1 PTX | 1 | 14 | 0 | 0 | 0 | 1 | 0 | 0 | 0 | 0 |

The Linux build has 153 fatbins: 459 PTX images for sm_75/80/90 and 765 cubins
for sm_86/89/120a/103/121a, or 8,257 kernel instantiations per architecture.
The earlier Windows DLL row covered one fatbin, not the whole library; this
build replaces it. `cuobjdump --list-elf` and `nvdisasm` 13.5 disassembled the
153 cubins for each of sm_86, sm_89, sm_120a, sm_103 and sm_121a, which are the
code those drivers run instead of the older PTX. The SASS table is the
measurement of the hot kernels:

| workload | functions | SASS instr | atom | red | mma | IMMA | HMMA | OMMA | shfl | vote |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp b13146, sm_86 cubins | 8,257 | 8,356,240 | 324 | 94 | 179,840 | 95,748 | 84,092 | 0 | 80,711 | 910 |
| of which matmul, attention and elementwise | 5,766 | 7,522,520 | 14 | 0 | 169,668 | 95,748 | 73,920 | 0 | 70,815 | 268 |
| of which CUB sort, top-k and other | 2,491 | 833,720 | 310 | 94 | 10,172 | 0 | 10,172 | 0 | 9,896 | 642 |
| llama.cpp b13146, sm_89 cubins | 8,257 | 8,034,152 | 324 | 94 | 179,840 | 95,748 | 84,092 | 0 | 81,951 | 910 |
| of which matmul, attention and elementwise | 5,766 | 7,206,424 | 14 | 0 | 169,668 | 95,748 | 73,920 | 0 | 72,055 | 268 |
| llama.cpp b13146, sm_120a cubins | 8,257 | 8,259,240 | 314 | 105 | 178,529 | 87,684 | 84,125 | 6,720 | 86,768 | 891 |
| of which matmul, attention and elementwise | 5,766 | 7,252,936 | 14 | 0 | 168,324 | 87,684 | 73,920 | 6,720 | 76,978 | 228 |
| llama.cpp b13146, sm_103 cubins | 8,257 | 8,768,288 | 314 | 104 | 179,873 | 95,748 | 84,125 | 0 | 86,623 | 873 |
| of which matmul, attention and elementwise | 5,766 | 7,771,880 | 14 | 0 | 169,668 | 95,748 | 73,920 | 0 | 76,978 | 246 |
| llama.cpp b13146, sm_121a cubins | 8,257 | 8,619,320 | 314 | 105 | 194,017 | 102,148 | 84,125 | 7,744 | 86,723 | 891 |
| of which matmul, attention and elementwise | 5,766 | 7,613,016 | 14 | 0 | 183,812 | 102,148 | 73,920 | 7,744 | 76,933 | 228 |

All five architecture rows come from
llama-b13146-bin-ubuntu-cuda-13.5-x64.tar.gz in the same release. From a fresh
download:

```sh
curl -LO https://github.com/ggml-org/llama.cpp/releases/download/b13146/llama-b13146-bin-ubuntu-cuda-13.5-x64.tar.gz
tar -xzf llama-b13146-bin-ubuntu-cuda-13.5-x64.tar.gz
cuobjdump -arch sm_86 -sass llama-b13146/libggml-cuda.so > sass-sm_86.txt
cuobjdump -arch sm_89 -sass llama-b13146/libggml-cuda.so > sass-sm_89.txt
cuobjdump -arch sm_103 -sass llama-b13146/libggml-cuda.so > sass-sm_103.txt
cuobjdump -arch sm_120a -sass llama-b13146/libggml-cuda.so > sass-sm_120a.txt
cuobjdump -arch sm_121a -sass llama-b13146/libggml-cuda.so > sass-sm_121a.txt
HOT='mul_mat_q|mul_mat_vec|flash|dequant|soft_max|norm|rope|cpy|set_rows'
python tools/ptx_census.py --sass sass-sm_86.txt
python tools/ptx_census.py --sass --filter "$HOT" sass-sm_86.txt
python tools/ptx_census.py --sass --filter "$HOT" --invert sass-sm_86.txt
python tools/ptx_census.py --sass sass-sm_89.txt
python tools/ptx_census.py --sass --filter "$HOT" sass-sm_89.txt
python tools/ptx_census.py --sass sass-sm_103.txt
python tools/ptx_census.py --sass --filter "$HOT" sass-sm_103.txt
python tools/ptx_census.py --sass sass-sm_120a.txt
python tools/ptx_census.py --sass --filter "$HOT" sass-sm_120a.txt
python tools/ptx_census.py --sass sass-sm_121a.txt
python tools/ptx_census.py --sass --filter "$HOT" sass-sm_121a.txt
```

`--filter 'mul_mat_q|mul_mat_vec|flash|dequant|soft_max|norm|rope|cpy|set_rows'`
produces the hot rows; add `--invert` for the sm_86 other row. The `mma kinds`
line produces the IMMA/HMMA/OMMA split, and the total rows are the same command
without a filter. On sm_86, all 95,748 IMMA are in the hot row; the other row is
HMMA only. On sm_89, sm_120a, sm_103 and sm_121a, all IMMA and OMMA are in the
hot row; the remaining functions are HMMA only.

On sm_86, the hot families are `mul_mat_q` (2,632 instantiations, 3,622,664
SASS instructions, 95,844 mma, no atomics or shuffles), `flash_attn` (1,743
instantiations, 3,253,672 instructions, 73,824 mma, 35,599 shfl) and
`mul_mat_vec` (933 instantiations, 520,576 instructions, 33,525 shfl, no mma).
Each family count is a `--filter <name>` run of the same tool.

The table gives the IMMA, HMMA and OMMA counts for all five architectures.
IMMA is 95,748 on sm_86, sm_89 and sm_103, 87,684 on sm_120a and 102,148 on
sm_121a; HMMA is 84,092 on sm_86 and sm_89 and 84,125 on the other three. OMMA
appears only on sm_120a and sm_121a: 6,720 and 7,744; sm_103 has none. Quantized
matmul is integer tensor-core work, so an emitter that covers only HMMA is not
enough. SASS does not distinguish wmma from mma; the PTX census shows 755,816
`mma` and no `wmma`, so this build does not use the wmma path.

On sm_86, the 324 atomics and 94 reductions are almost all in CUB's radix sort,
segmented sort and top-k kernels, not in the matmul or attention path:
`--filter cub47` puts 296 atomics and 78 reductions in 37 CUB functions. The
Blackwell totals are 314 atom and 104 to 105 red, with 14 atom and 0 red in the
hot rows. The first blocker is therefore not atomics: it is the IMMA volume, the
80,711 to 86,768 warp shuffles, and the fact that PTX exists only for
sm_75/80/90, so the sm_86+ cubins are the only code for those architectures.
The control is the repo's histogram-atomics and warp-shuffle kernels, compiled
by NVIDIA NVRTC with no toolkit installed.
Modules per process is still unmeasured: it needs a trace from a running CUDA
process, which this machine cannot produce without a GPU. On a machine with a
GPU, capture the driver calls with:

```sh
ltrace -e 'cuModuleLoad*+cuLibraryLoad*+cuLaunchKernel*+cudaLaunchKernel*' ./app 2> cuda-trace.log
```

`--trace cuda-trace.log` counts every line that contains a name starting
`cuModuleLoad` or `cuLibraryLoad`; arguments and return values are ignored.
`cuLaunchKernel*` and `cudaLaunchKernel*` lines are counted separately. Keep one
process per log, because `modules_per_process` is the number of module-load
lines in the file. If the runtime resolves the driver through `dlsym`, use a
driver-level shim that logs the same names.

This step is worth doing even if the rest of the plan is never funded: it is the
only measurement of what CUDA workloads actually need from this machine.

### Z1 — Can more than one module be resident? (≈1–2 weeks)

cuda_mapping.md 7.13. Two candidate answers: link images relocatable with
per-module base addresses, or rebase in the loader. Either is a change to the
kernel packaging path, not to PTX.

**Exit gate.** Two modules from two different libraries are resident and
launchable in one process, on `simx` **and** `rtlsim`, with a test that fails if
the second load is refused. **Kill criterion.** If neither approach works without
a loader change in the GRX-G100 repo, this becomes a proposal to that repo before
it becomes a GRXCP phase — the dependency stays one-directional (AGENTS.md §2).

**Z1 result, 2026-11-20 — read from source, not run.** The two candidates are
not the same size, and one of them does not exist: a `.vxbin` has no relocation
information left in it, so the loader has nothing with which to rebase, while the
base is already a per-launch 64-bit value in the KMU descriptor. That makes
per-module link bases sufficient and puts the dependency the right way round —
the work is a base allocator and a collision error, all in GRXCP; the
build-time slot check and its negative control are written. The rebase-in-loader
answer becomes a GRX-G100 proposal and is off the critical path. The detail,
with the source citations, is in `cuda_mapping.md` 7.13.

**What that changes here, and what it does not.** Z1 stops being a risk to the
route: residency is a packaging decision, and a PTX front end is the easy case
because it owns its own link and can ask for a fresh base per module. The corner
that stays sharp is a prebuilt image somebody else shipped, whose base was fixed
by its builder; those remain one-per-address, which is a reason to prefer
forwarding to a library over loading a vendor's device archive.

**Why the gate is still open.** Nothing was run. This machine has no device
toolchain and no configured GRX-G100 build, so no image was linked at a second
base and no module was loaded twice. Until the test above exists and passes on
both backends, the claim is source-level, and `cuda_mapping.md` 7.13 says so in
its own words.

**What now exists, and is unrun.** The gate is written: `--slot N` and the
placement check in `ci/build_kernel.sh`, and `tests/libs/test_two_modules.cpp`
driven twice by `ci/run_real.sh` — two bases, which must pass interleaved, and
one base, which must be refused. Two pieces of 7.13's list are still missing, and
neither is the test: the runtime has no base allocator for an image that arrives
at run time, and a base collision still reaches the caller as
`grxErrorInvalidValue` rather than as "these two images share an address". The
first is Z1's remaining exposure — it is the piece a front end supplies by
ownership of the link, and it is why a prebuilt image from a third party stays
one-per-address.

### Z2 — One real kernel, end to end (≈3–4 weeks)

The smallest kernel from Z0's census that still contains a branch and a loop.
Lower its PTX to the intrinsics VOLT emits, run it on `simx` and `rtlsim`, and
gate it numerically against a CPU reference — exactly, where CUDA would be exact.

**Exit gate.** Correct on both backends, and the emitted image contains a nonzero
`vx_split`/`vx_join` count for the branch that the PTX has. That second clause is
not decoration: it is 7.27's lesson, and a kernel that passes while emitting no
reconvergence will pass on uniform data and fail on the first divergent one.

**Kill criterion.** Divergence reconstruction fails on this kernel. If it does,
the concept does not transfer, and Z-B is the whole of what we keep.

### Z3 — Divergence and numerics at scale (≈2–3 months)

Twenty to thirty kernels from a real workload, chosen for divergence and not for
convenience: early returns, nested divergent loops, `__syncthreads` under a
conditional, and at least one `atomicAdd` if 4.2 has been decided.

Two gates, both structural rather than statistical:

- **Reconvergence census per kernel** against the divergence its PTX actually
  contains, the way the existing split-count check does it.
- **Numerics**, bit-exact where CUDA would be bit-exact, and ULP-bounded with a
  *stated* bound per operation where it would not. The rule from AGENTS.md §4
  applies unchanged: a red run is not answered by widening a tolerance.

**Exit gate.** A published pass rate over the kernel set, in the posture of the
existing conformance report — a number that can go up, printed where people can
see it. **This is the point at which the phrase "CUDA support" may first be used,
and not before.**

### Z4 — Library forwarding (parallel from week 1, ≈3–6 weeks)

A cuBLAS-shaped entry point over grxBLAS, routed by device type and operand
types — the NPU and the PTA tile take int8 and nothing else, the GPU's tensor
unit takes fp16, plus int8 where it was built for it. Independent of every
other step, valuable if all of them fail, and the same work the PTA path
needs.

**Exit gate.** A real consumer — a source port that keeps its cublas calls and
links the shim, not a binary drop-in (section 5.3) — has a GEMM call land on
grxBLAS and, with a PTA device selected, on the tile, with `analogGemm`
reported. The numerical gate is section 5.3's, not a fresh one: every
forwarded call compared bitwise against a direct grxBLAS call on the same
inputs, the status translation forced through each failure path, and the
checked-in symbol list matched exactly — all of it on simx and rtlsim.

### What the ordering buys

Z0 and Z1 together cost about three weeks, and only Z0 can still disqualify the
route. Its atomics census is the cheapest fact in this plan and the one most
likely to disqualify it, and it is not about translation quality. Z1's result
turned residency into a packaging decision whose gate is written and unrun; its
remaining exposure is a base allocator, which is work rather than a verdict.
What the ordering buys is that the disqualifying question is asked before a
line of compiler is written.

---

## 8. What this plan will not claim

These are AGENTS.md's honesty rules applied to a new surface, and they are
stricter than the surface is comfortable with.

- **No "CUDA support" until Z3 publishes a rate.** Before that, the honest
  sentence is "GRXCP can translate some CUDA binaries", with the set named.
- **`warpSize` is not faked.** 32 is what PTX assumes; a device reporting 32 while
  executing 32-wide is fine, and one reporting 32 while executing four is a lie
  that produces wrong answers in `__shfl` code. If the warp width differs, the
  layer must refuse those kernels.
- **Any emulation gets a property flag** — the pattern `warpShuffleIsEmulated`,
  `eventTimingIsDeviceSide` and `analogGemm` already establish. A PTX path that
  legalises a 16x16x16 fragment into four tiles is emulating, and says so.
- **No performance claim transfers from ZLUDA.** "Near-native on AMD" is a
  statement about a machine with atomics, a fixed warp width, a 16x16x16 tensor
  tile, and no 9418-cycle launch preamble. None of those is true here.
- **No NVIDIA code, and no Dark API dependency in a shipped path — Z-C
  included.** Reading a file format is not the same as depending on an
  undocumented interface, and only the first is acceptable in the product. The
  cublas_v2.h Z-B ships is written here from the published interface, not copied
  from the toolkit, and where ZLUDA reaches an entry point through
  `cuGetExportTable`, the shim refuses that call rather than depending on the
  table.

---

## 9. The conflict this raises, stated rather than resolved

[The developer-interface proposal](developer_interface.md) argues that the
developer is the one who **never writes a kernel**, that the route is graph
ingestion below the framework, and that of the three audiences it names, the one
porting existing CUDA — audience (1) — is **not pursued**; `grxify` and the compat
header stay because they cost nothing, and stop being roadmap items.

ZLUDA is not audience (1). It is a fourth option that page did not have:
**accept CUDA-shaped work without building an ingestion layer, by letting the
framework's own kernels run.** That is audience (3)'s need, met from the opposite
direction.

Both cannot be funded at once, and the choice turns on two facts:

1. **The launch preamble.** 51.4% of a transformer block is per-launch fixed
   cost. An eager framework issuing one launch per operator loses here no matter
   how good the translator is. A framework whose kernels are already fused
   (llama.cpp's are; inductor's are; PyTorch eager's are not) is a different
   proposition, which is why Z0 counts *launches per module*, not just
   instructions.
2. **What the buyer cannot get otherwise.** Graph ingestion requires the
   customer to convert a model. A driver shim requires no conversion — only a
   binary inside the surface it can reach (section 5). That is ZLUDA's entire
   value proposition, and it is a real one or the project would not exist.

**The question for the project owner, which this document does not answer:** is
the goal to run unmodified CUDA binaries (Z-C, and then the plan is a
multi-quarter programme with an NVIDIA ABI at its centre), or to accept
CUDA-shaped work without an ingestion layer (Z-A and Z-B, and then the plan is
what section 7 describes)? Z0 is designed to inform that choice with counts, not
with arguments.

The two are not exclusive forever — Z-B's forwarding is work either branch
would need — but a plan that assumes Z-C without saying so would be the
expensive mistake here.

---

## 10. Licensing, briefly

ZLUDA is dual Apache-2.0 / MIT; this repository is Apache-2.0. Vendoring source
is compatible in either direction, and Apache-2.0's patent grant is the one we
would want. Two conditions that are easy to forget: keep the `NOTICE` file, and
mark modified files if we fork rather than vendor. The project is not commercially
funded, so a fork is a real possibility and a dependency on upstream's roadmap is
not.

---

## 11. What to do first, concretely

1. **Z0's census** — offline, no AMD hardware, one week. It is the only step
   that measures demand rather than arguing about it.
2. **The atomics question** to the GRX-G100 team, asked early rather than at
   phase start (the same discipline the roadmap already applies to its upstream
   dependencies): is `VX_CFG_EXT_A_ENABLED` ever on? Z1's packaging half no
   longer waits on them — reading the path showed per-module link bases are
   sufficient — so the base allocator and the collision error are GRXCP work.
3. **Z4 started in parallel** — the forwarding that gives a source port its
   cublas calls on grxBLAS, not a path for unmodified binaries (section 5.3) —
   because it is worth doing even if Z2 fails.
4. **Write nothing into the roadmap until Z2 passes or fails.** A phase added
   before the concept is demonstrated is a commitment made on an assumption, which
   is the mistake 7.27's two prior retractions were made of.
