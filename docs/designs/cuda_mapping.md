# CUDA → GRXCP Concept Mapping and Gap Register

**Status:** Reference tables for the GRXCP design.
**Purpose:** every CUDA concept, mapped to the GRX-G100 mechanism that backs
it, with an honest status. Nothing in these tables is aspirational unless the
Status column says so.
**Companion:** [`grxcp_architecture.md`](grxcp_architecture.md),
[`grxcp_roadmap.md`](grxcp_roadmap.md).

Status legend:

| Mark | Meaning |
|---|---|
| **HW** | The hardware mechanism exists in GRX-G100 today |
| **SW** | Exists in GRX-G100 software (`vortex2.h`, `vx_*` headers) today |
| **NEW** | GRXCP must build it; no hardware or driver change needed |
| **DRV** | Needs GRX-G100 driver/CP work (tracked in that repo's open items) |
| **ISA** | Needs a hardware/ISA change |
| **OUT** | Deliberately out of scope for v1 |

---

## 1. Execution model

| CUDA | GRX-G100 mechanism | Status |
|---|---|---|
| thread | lane within a warp | HW |
| warp (32 threads) | warp, `VX_CFG_NUM_THREADS` (32 in the flagship config) | HW |
| thread block / CTA | CTA, admitted to a fixed-stride LMEM slot by `VX_cta_dispatch` | HW |
| thread block cluster (Hopper) | CTA cluster — `CLUSTER_DIM_{X,Y,Z}` DCRs, KMU two-level grid walk, K consecutive LMEM slots | HW |
| grid | KMU grid walk | HW |
| SM | core (`VX_CFG_NUM_CORES` × `VX_CFG_NUM_CLUSTERS`) | HW |
| GPC | cluster | HW |
| warp scheduler | `VX_scheduler`, one per SM partition | HW |
| SIMT divergence / reconvergence | IPDOM stack: `SPLIT` / `JOIN` / `PRED` (`vx_split`, `vx_join`, `vx_pred`) | HW+SW |
| zero-overhead warp switching | resident warp state in hardware registers | HW |
| `threadIdx` / `blockIdx` / `blockDim` / `gridDim` | `VX_CSR_CTA_THREAD_ID_{X,Y,Z}` (0xCD3–5), `CTA_BLOCK_ID_*` (0xCD6–8), `CTA_BLOCK_DIM_*` (0xCD9–B), `CTA_GRID_DIM_*` (0xCDC–E), read through `vx_spawn2.h` | HW+SW |
| `warpSize` | `VX_CAPS_NUM_THREADS` | SW |
| `__syncthreads()` | `vx_barrier(cta_id, num_warps)` → `BAR` instruction | HW+SW |
| `__syncwarp()` | implicit within a warp (lockstep SIMT); compiler fence only | HW |
| `this_grid().sync()` (cooperative) | `VX_gbar_unit`, `vortex::gbarrier` — **cluster-scoped**, so grid-wide only on a single-cluster device | HW+SW — §7.17 |
| `cuda::barrier` / mbarrier with transaction count | `vx_barrier_arrive` / `_wait` / `_expect_tx` | HW+SW |
| launch bounds / occupancy | fixed-stride slot allocator; `usable_slots = min(NUM_WARPS, ⌊LMEM/stride⌋)` | HW |
| dynamic parallelism (device-side launch) | no device-side KMU programming path | OUT |
| CUDA graphs | — | OUT (v2; `vx_enqueue_commands` batching is the natural substrate) |

---

## 2. Memory model

| CUDA | GRX-G100 mechanism | Status |
|---|---|---|
| registers | per-thread register file, 4 GPR + 2 VGPR banks | HW |
| `__shared__` | LMEM carve-out; base from `VX_CSR_CTA_LMEM_ADDR` (0xCDF) | HW+SW |
| dynamic `__shared__` (extern) | `vx_launch_info_t.lmem_size` → per-kernel `aligned_lmem_size` stride | SW |
| distributed shared memory (cluster) | consecutive fixed-stride slots; peer base = `base + rank·stride`; DXA multicast writes | HW |
| global memory | HBM/device DRAM via L2 | HW |
| local memory (spill) | per-thread spill region | HW |
| `__constant__` | **no exposed broadcast constant path** | NEW/ISA — §7.2 |
| texture / surface | TEX units + TCACHE in hardware; `grx::tex<>` samples in software from global memory | HW; compute path emulated, `textureIsEmulated` = 1 — §7.8 |
| L1 / shared carve-out (`cudaFuncSetAttribute`) | unified L1/shared carve-out DCR | HW planned (`gpu_chip_design.md` §5.4, Phase 2 of that roadmap) |
| unified virtual addressing | single global VA space, SATP programmed at init | HW (VM builds) |
| managed / unified memory | SVM under the device MMU | HW where `VX_CAPS_VM_SUPPORT`; **not on FPGA paths** (CP §10 item 2) |
| pinned host memory | `VX_MEM_HOST` allocations reachable by the CP host master | SW |
| `cudaMemcpy` H2D/D2H/D2D | `CMD_MEM_WRITE` / `CMD_MEM_READ` / `CMD_MEM_COPY` via CP DMA | HW+SW |
| `cudaMemcpy2D` / `cudaMemcpy3D` | 2D decomposed into row transfers; no 3D path | SW; 3D absent — 2D per slice |
| `cudaMemset` | `vx_enqueue_fill_buffer` | SW |
| `atomicAdd` and friends | AMO unit at the LLC, **only where `VX_CFG_EXT_A_ENABLED`** | HW/ISA — §7.16 |
| `cuda::atomic` scopes (block/device/system) | LMEM / L2-AMO / host-visible + `CMD_CACHE_FLUSH` | HW+SW where the A extension is built in — §7.16 |
| `__threadfence*()` | `vx_fence` | HW+SW |
| `cudaMemcpyAsync` (device-side, `cp.async`) | DXA async copy, `vx_dxa_issue_{1..5}d_wg` | HW+SW |
| TMA (bulk tensor async copy) | DXA multi-dimensional descriptors (up to 5D) + multicast | HW+SW |

---

## 3. Host runtime

| CUDA Runtime | GRXCP | Backed by |
|---|---|---|
| `cudaGetDeviceCount` | `grxGetDeviceCount` | `vx_device_count` |
| `cudaSetDevice` / `cudaGetDevice` | `grxSetDevice` / `grxGetDevice` | host-side table |
| `cudaGetDeviceProperties` | `grxGetDeviceProperties` | `vx_device_query` (all 18 caps IDs) |
| `cudaDeviceSynchronize` | `grxDeviceSynchronize` | `vx_queue_finish` on every queue |
| `cudaMalloc` / `cudaFree` | `grxMalloc` / `grxFree` | slab allocator over `vx_buffer_create` |
| `cudaMallocHost` | `grxMallocHost` | `vx_buffer_create(VX_MEM_HOST)` |
| `cudaMallocManaged` | `grxMallocManaged` | SVM; gated on `VX_CAPS_VM_SUPPORT` |
| `cudaMemcpy*` | `grxMemcpy*` | `vx_enqueue_read/write/copy(+_rect)` |
| `cudaMemset*` | `grxMemset*` | `vx_enqueue_fill_buffer` |
| `cudaHostRegister` | `grxHostRegister` | returns `NotSupported`; no driver path pins arbitrary host pages — use `grxMallocHost` |
| `cudaPointerGetAttributes` | `grxPointerGetAttributes` | allocator interval map |
| `cudaStreamCreate*` | `grxStreamCreate*` | `vx_queue_create` |
| `cudaStreamSynchronize` | `grxStreamSynchronize` | `vx_queue_finish` |
| `cudaStreamWaitEvent` | `grxStreamWaitEvent` | `vx_enqueue_wait_value` |
| `cudaEventCreate/Record/Synchronize` | `grxEvent*` | `vx_event_create` / `vx_enqueue_signal` / `vx_event_wait_value` |
| `cudaEventElapsedTime` | `grxEventElapsedTime` | `vx_event_get_profiling` (DRV — CP §10 item 9) with host-clock fallback |
| `cudaLaunchKernel` | `grxLaunchKernel` | `vx_enqueue_launch` |
| `cudaLaunchKernelEx` (cluster, priority) | `grxLaunchKernelEx` | `vx_launch_info_t.cluster_dim`, queue priority |
| `cudaLaunchCooperativeKernel` | `grxLaunchCooperativeKernel` | global barrier legality check + launch |
| `cudaModuleLoad` / `cuModuleGetFunction` | `grxModuleLoad` / `grxModuleGetFunction` | `vx_module_load_file` / `vx_module_get_kernel` |
| `cudaFuncGetAttributes` | `grxFuncGetAttributes` | `vx_kernel_get_max_block_size`, `vx_kernel_address`; `numRegs` measured by `grxcc`, -1 when unmeasured — §7.21 |
| `cudaOccupancyMaxActiveBlocksPerMultiprocessor` | `grxOccupancy…` | computed from the documented slot formula |
| `cudaGetLastError` / `cudaPeekAtLastError` | `grxGetLastError` / `grxPeekAtLastError` | thread-local sticky error |
| `cudaDeviceEnablePeerAccess` | `grxDeviceEnablePeerAccess` | returns `NotSupported` in v1 |
| `cudaGraph*` | — | OUT |
| IPC, MPS, multi-process | — | OUT |

---

## 4. Device-side language

| CUDA | GRXCP | Backed by |
|---|---|---|
| `__global__` | `__global__` | `annotate("vortex.kernel")` + `__vx_kentry_<name>` in `.vx_entry` |
| `__device__` | `__device__` | ordinary device-target function |
| `__host__ __device__` | same | dual-emission in `grxcc` |
| `__shared__` (static) | `__shared__` via `grxcc`; `grx::shared_memory<T>()` when built by hand | per-kernel struct over the CTA's LMEM slot; size in the descriptor's `static_smem` — §7.10 |
| `__constant__` | `__constant__` | NEW — §7.2 |
| `__restrict__`, `__ldg` | same | load hints |
| `kernel<<<g,b,s,st>>>(…)` | same syntax | `__grxPushCallConfiguration` + stub → `grxLaunchKernel` |
| `printf` in kernel | `printf` | `vx_printf` |
| `assert` in kernel | `assert` | trap + `vx_printf` |
| `__launch_bounds__` | `__launch_bounds__` | metadata into the `.vxbin` footer (Phase 4) |
| `clock()` / `clock64()` | `grx::clock64()` | `vx_rdcycle` |
| `__activemask()` | `__activemask()` | `vx_active_threads()` |
| `__ballot_sync(mask, p)` | same | `vx_vote_ballot` |
| `__any_sync` / `__all_sync` | same | derived from ballot |
| `__shfl_sync` and variants | same | `SHFL.IDX/UP/DOWN/BFLY` — §7.1, closed |
| `__popc`, `__clz`, `__brev`, `__ffs` | same | RISC-V Zb* bit-manipulation |
| `__fmaf_rn`, fast-math intrinsics | same | FPU |
| `nvcuda::wmma::fragment` etc. | `grx::wmma::fragment` | `vortex::tensor::wmma_context<NT, …>` |
| `wmma::fragment<…, __half>` / int8 | `grx::wmma::fragment<…, half>`; int8 not here yet | dense fp16 and fp32 only; int8 needs a wrapper and a build with `VX_CFG_TCU_INT8_ENABLE` — §7.19 |
| warp-group MMA (`wgmma`) | — | not exposed; `wgmma_context` exists, the wrapper is not here and `VX_CFG_TCU_WGMMA_ENABLE` is off — §7.19 |
| 2:4 structured sparsity | — | not exposed; needs `VX_CFG_TCU_SPARSE_ENABLE` and a metadata fragment — §7.19 |
| MX / block-scaled formats (mxfp8/mxfp4) | — | not exposed; formats exist in the configuration, no wrapper — §7.19 |
| `cuda::pipeline`, `memcpy_async` | `grx::memcpy_async` for 1D/2D tensor-map tiles; `pipeline<Stages>` not here yet | `vx_dxa_issue_*_wg` + `vx_barrier_expect_tx` |
| `cooperative_groups::thread_block` | `grx::cg::thread_block` | `__syncthreads()`, CTA CSRs |
| `cooperative_groups::thread_block_tile<N>` | `grx::cg::thread_block_tile<N>` | segmented `SHFL`/`VOTE`; N must be ≤ the warp width — §7.9's problem, same answer |
| tile `reduce` / `inclusive_scan` / `exclusive_scan` | same | butterfly and Hillis-Steele over the shuffle |
| `cooperative_groups::coalesced_threads()` | `grx::cg::coalesced_threads()` | `vx_active_threads()` + popcount ranking |
| `cooperative_groups::cluster_group` | `grx::cg::cluster_group` | `vortex::group_barrier`; `map_shared_rank` needs an explicit stride — §7.18 |
| `cooperative_groups::grid_group` | `grx::cg::grid_group` | `vortex::gbarrier` — §7.17 |
| `cooperative_groups::labeled_partition` / `binary_partition` | — | OUT of v1 |
| `__match_any_sync` / `__match_all_sync` | — | no match instruction | OUT |
| ray tracing intrinsics | `grx::rt` | RTU (`vx_raytrace.h`) — no CUDA analogue in the runtime API; OptiX-shaped, out of v1 |

---

## 5. Compilation

| CUDA | GRXCP | Notes |
|---|---|---|
| `nvcc` | `grxcc` | host/device split driver; Phase 4 |
| PTX (virtual ISA) | SPIR-V (Path A) / LLVM IR (Path B) | the fat binary can carry either as a JIT fallback |
| SASS (machine ISA) | RISC-V + Vortex SIMT extensions | `TMC`/`WSPAWN`/`SPLIT`/`JOIN`/`PRED`/`BAR`, TCU, DXA |
| cubin | `.vxbin` | `[min_vma][max_vma][image][VXSYMTAB]` |
| fatbin | `.grxfat` in `.grxfatbin` ELF section | multi-entry: xlen × isa_flags |
| `__cudaRegisterFatBinary` / `RegisterFunction` | `__grxRegisterFatBinary` / `__grxRegisterFunction` | static-init constructors |
| `-gencode arch=compute_90` | `-grx-arch=g100`, ISA-flag matching | matches `VX_CAPS_ISA_FLAGS` at load |
| `nvdisasm` | `llvm-objdump` on the `.vxbin` ELF | already works |
| NVRTC (runtime compilation) | `grxrtc` | Phase 6; POCL already JITs SPIR-V today |

---

## 6. Libraries and tools

| CUDA | GRXCP | Notes |
|---|---|---|
| cuBLAS | grxBLAS | level 1 (`Saxpy`, `Sscal`) and level 2 (`Sgemv`) are scalar kernels; `Sgemm` scalar; `GemmEx` on TCU + DXA staging; also the NPU's entry point |
| cuDNN | grxDNN | implicit-GEMM conv, attention |
| cuFFT | grxFFT | |
| cuRAND | grxRAND | Philox/XORWOW, no HW dependency |
| cuSPARSE | grxSPARSE | LLC AMO for scatter |
| Thrust / CUB | `grx::par` | header-only |
| `nvidia-smi` | `grx-smi` | |
| Nsight Compute / Systems | `grx-prof` | v1 ships: MPM counters, occupancy, Chrome/Perfetto trace — see [`grx_prof.md`](grx_prof.md); roofline still open |
| compute-sanitizer | `grx-sanitize` | v1 ships: outlined ASan callbacks + the allocator's own map — see [`grx_sanitize.md`](grx_sanitize.md) |
| `cuda-gdb` | `grx-gdb` | existing GDB/OpenOCD kernel-debug path |
| `hipify` | `grxify` | source translator |

---

## 7. Gap register

The honest list. Each gap says who must fix it and what it blocks.

### 7.1 General warp shuffle — **CLOSED: the instructions were already there**

This entry used to open "highest impact" and describe `__shfl_sync` as staged
through local memory at roughly an order of magnitude the cost of a register
shuffle, with a proposed WSHFL ISA extension as the fix and
`grxDeviceProp_t.warpShuffleIsEmulated = 1` reporting the state.

That is no longer true, and the reason is worth recording. The ISA has the
instructions and has had them for a while: `SHFL.UP`, `SHFL.DOWN`, `SHFL.BFLY`,
`SHFL.IDX` and `VOTE.ALL / ANY / UNI / BAL`, exposed in `vx_intrinsics.h` with
no `VX_CFG` gate and implemented in the SimX ALU. GRXCP was emulating something
the hardware does in one instruction, and saying so in its device properties —
honest about GRXCP, wrong about the device. Nobody had looked since the header
was written.

`grx_warp.h` now issues them directly and the emulation is deleted rather than
kept as a fallback. The SHFL instructions implement NVIDIA's segmented
semantics exactly — a control word carrying a clamp and a segment mask, with
out-of-segment lanes keeping their own value — so CUDA's `width` argument maps
onto them arithmetically:

    seg_mask = ~(width - 1)      minLane = lane & seg_mask
    clamp    = width - 1         maxLane = minLane | (clamp & ~seg_mask)

`tests/kernels/warp/` checks all four forms against CUDA semantics at two
segment widths on a real device, plus the vote family and a kernel that
shuffles beside its own shared memory. `warpShuffleIsEmulated` reports 0, and
`tests/unit/test_device_props.cpp` asserts it stays that way.

**The lesson, which outlives the entry.** A gap register is a claim about the
present, and it decays. This one cost the platform a documented "highest impact
hardware gap" that had already been closed upstream. Anything in this file
describing a missing capability should be re-checked against the current
sysroot before it is planned around.

### 7.2 `__constant__` memory — **NEW / possibly ISA**

No exposed broadcast-constant path. The chip design lists a 64 KB constant
space with a constant cache (`gpu_chip_design.md` §7.1) but nothing
implements or exposes it.

- **v1 mitigation:** `__constant__` lowers to read-only global memory with a
  non-coherent load hint. Semantically correct; loses the broadcast
  bandwidth advantage.
- **Fix:** either a real constant cache path, or accept the mitigation
  permanently and document it. The mitigation is nearly free and may simply
  be the right answer — see architecture doc §11 open question 4.

### 7.3 Stream concurrency — **DRV**

Streams are semantically correct from Phase 1 but physically serialized: CP
`NUM_QUEUES` defaults to 1, the emulation CP models only `q0_`, the runtime
serializes launches, and real per-queue concurrency depends on the QMD-style
atomic `CMD_LAUNCH` replacing today's ~18-`CMD_DCR_WRITE` launch dance
(`command_processor.md` §10 items 5–6).

- **Blocks:** copy/compute overlap, multi-stream throughput — the reason
  most CUDA code uses streams at all.
- **Fix:** GRX-G100 side. GRXCP's Phase 5 tracks and consumes it.

**Now measured rather than asserted.** The sentence above gated an entire phase
and nobody had re-checked it since it was written, so
`tests/repro/stream_overlap/` checks it directly. Two kernels rendezvous through
a device global: a `waiter` spins on it with a bounded budget, a `setter` writes
it, one per stream, waiter enqueued first.

The iteration number is the whole answer, and getting that right took two tries:

| result | meaning |
|---|---|
| saw it at iteration **> 0** | **overlap** — the waiter was already spinning when the setter ran |
| never saw it | **serialized** for that run — the waiter ran its whole budget and the setter still had not run |
| saw it at iteration **0** | **inconclusive** — the flag was set on the first read, so the setter finished *before* the waiter began |

The third case is about a third of runs, and a first version that counted it as
overlap reported overlap half the time on a device that has none. Every sighting
was at iteration 0 exactly — never 500, never 1200 — which is what identifies it
as reordering rather than concurrency.

**Result on simx: serialized, with no ordering between independent streams.**
Across trials, zero overlapped and the rest either ran the full budget or were
reordered. Both readings are consistent, and the second is not a defect: CUDA
promises no ordering between independent streams either. It does mean a naive
overlap test is flaky, which is why the repro runs several trials and concludes
from the set.

The repro carries a control for the *detector*, not just for the device: the
waiter can set the flag itself halfway through its own spin, and must then
report that iteration. Without it, "never saw it" could equally mean the
measurement cannot see a mid-spin sighting at all. That control had to be run
with the setter **not launched**, because otherwise the same reordering race
sets the flag before the waiter's first read — which is exactly how its first
version failed.

### 7.4 Device-side event timing — **DRV**

`vx_event_get_profiling` works: the driver stamps queued/submit/start/end for
every command, and `grxEventElapsedTime` uses those rather than the host
timestamps it captures at record, because they bracket execution instead of
submission.

They are still **host** timestamps, taken in the driver's queue worker either
side of the call that runs the command. The command processor writes back no
device timestamps, so `eventTimingIsDeviceSide` stays 0 — and on a simulator
the distinction is the whole story: `end - start` measures how long **SimX**
took, which says nothing about how long the device would take. `grx-smi` and
`grx-conform` say so on simulator backends rather than leaving the number to
be misread.

A kernel that needs real device time reads the device's own cycle counter,
`grx::clock64()`, and writes it out. Any performance claim in this project has
to come from that, or from the simulator's own cycle statistics — never from
event elapsed time on a simulator.

**And that counter has a scope, which is one launch.** See 7.25.

### 7.25 `VX_CSR_MCYCLE` restarts at zero at every launch **on simx only** — **SIM, silent**

The device's own cycle counter is the only clock that measures the device, and
its readings are comparable **within one launch on one core**. Not across
launches: `ProcessorImpl::run()` opens with `reset()`, which assigns a fresh
`PerfStats`, and MCYCLE reads `PerfStats::cycles`
(`sim/simx/processor.cpp`, `sim/simx/csr_unit.cpp`). Three stages sampled from
very different points in a transformer block all report their first warp
starting at ~4900 cycles.

Why it is listed as a gap rather than as a fact about simulators: nothing about
the numbers says so. Two launches produce two sets of small overlapping
timestamps, and `end - start` across them is a maximum over unrelated clocks
that has the shape, the units and the plausibility of a duration. The
cross-*core* case has been refused since `grx_cycles.h` was written; this one
had no detector at all.

It cost a real decision. `tests/bench/block_cycles.cpp` gave each of attention's
four launches its own region of one probe buffer and summarised the buffer,
believing the result was attention's cost. grxBLAS's sgemm kernel-selection rule
was then reverted on a 27.6% "regression" read off that number. Measured per
launch the sign flips: the reverted rule *saves* 5990 cycles on the block.

What catches it now is `grxCycleSummary::maxLive`, the greatest number of slots
live at once. A device holds `maxWarpsPerMultiProcessor × multiProcessorCount`
warps and not one more, so a buffer reporting more than that did not come from
one launch whatever its timestamps say — attention's reported 64 on a machine
that holds 16. The comparison is left to the caller, which is the one holding a
`grxDeviceProp_t`; `block_cycles.cpp` refuses such a span and prints why, and
`tests/unit/test_cycle_summary.cpp` gates the arithmetic in tier 1 where no
simulator is present at all.

**Checked against rtlsim, and it is the opposite.** This entry used to end "it
has not been checked against hardware or rtlsim, neither of which this project
can run yet (7.1)" — a caveat that went stale the moment rtlsim became runnable
and that nobody went back to close. Measured now: rtlsim does **not** restart
MCYCLE at a launch. `hw/rtl/core/VX_scheduler.sv` zeroes `cycles` only under
`if (reset)` and increments it under `if (busy)`, and `sim/rtlsim/processor.cpp`
issues `reset()` once from its constructor — `run()` pulses `start` and drains.
The counter free-runs per core, gated on that core's `busy`, exactly as silicon
would. **SimX is the outlier**, and the guess this entry closed with was right.

That inverts what the gap is. It is not "simulators zero the counter"; it is
**the two backends disagree about a counter neither of them announces**, and
code written against either one silently produces nonsense on the other. It cost
a second real decision: `tests/repro/launch_preamble/` swept seven grid sizes in
one process on rtlsim and reported a per-CTA dispatch cost that was the sweep's
own position, a multi-SM scaling wall was written into `grxcp_roadmap.md` phase
8 on it, and a question built on it was sent to the grxgpu team.

What catches *that* is a calibration rather than an invariant: four identical
launches, and if the readings climb, the counter is cumulative and no absolute
reading from it means anything. `tests/bench/block_cycles.cpp` runs it before
printing a preamble and reports `-1` when it fails; `--calibrate-only` runs just
the check. The first version compared **two** launches and asked whether the
second was half again the first — which fires on a four-block kernel and misses
on a small one, and reported "restarts per launch" on rtlsim. Monotonicity over
four does not depend on the ratio.

The `maxLive` refusal above is unaffected either way: a probe buffer holding two
launches is two launches whatever the counter does across the boundary.

### 7.5 Managed memory on FPGA paths — **DRV**

VM works on simx/rtlsim/gem5 and silently no-ops on FPGA (no `CP_SATP` decode,
no hardware page-table walker in `VX_cp_dma`, §10 item 2). GRXCP returns
`grxErrorNotSupported` for `grxMallocManaged` on those backends rather than
producing a pointer that quietly means something different.

### 7.6 Byte-exact DMA on FPGA — **DRV, correctness**

`VX_cp_dma` rounds transfers up to a 64-byte multiple with `wstrb` all-ones,
so a non-cache-line-aligned `grxMemcpy` can over-write neighbouring bytes on
FPGA (§10 item 1). Until the tail-`wstrb` fix lands, GRXCP's allocator
**pads every allocation to a 64-byte boundary and never sub-allocates within
a line** on FPGA backends. This costs a little memory and removes a
silent-corruption class.

### 7.7 Register-pressure occupancy — **SEMANTIC: registers do not gate admission**

Occupancy is bounded by warps, slots, and shared memory — not registers,
because `VX_cta_dispatch` does not gate admission on register count.
`grxFuncGetAttributes.numRegs` now reports a measured count (§7.21), but it
is a fact about the code, not an occupancy input. CUDA code that tunes
against `numRegs` will not see the block count it expects.

### 7.8 Texture/surface from compute — **NEW, and now emulated**

TEX units and TCACHE exist and are driven by the graphics path. Nothing exposes
them to compute kernels. **That has not changed.** What has changed is that
`grx::tex<>` now samples in SOFTWARE, out of ordinary global memory, in the
calling warp: `include/grx/device/grx_tex.h`, with the host side in
`include/grx/grx_texture.h`.

This is architecture section 10 rule 5's sanctioned exception and nothing
wider — an emulation reported through a device property, with the property as
part of the gate. `grxDeviceProp_t.textureIsEmulated` reads **1**, `grx-conform`
prints it, and the TEXTURE GATE checks that it still does, so a green run that
quietly stopped reporting the emulation fails.

What a port gets: correct values. What it does not get is the performance shape
texture code is written for — a bilinear fetch is four global loads and the
arithmetic between them, issued by the caller's own warp, with no texture cache
and no free clamping. Two further differences keep the compat entries at
PARTIAL rather than MAPPED: filter weights are full-precision float where NVIDIA
quantizes the fraction to 8 bits, and the only channel formats are `float` and
`float4` — integer formats with normalized reads are not here, and a port that
needs them fails to compile rather than reading garbage.

The hardware path stays open. This entry closes when TEX is reachable from
compute, and `textureIsEmulated` is what will say so.

### 7.24 Rounding builtins do not survive divergent codegen — **TOOLCHAIN**

`__builtin_floorf` on a **divergent** value does not compile for this device:

```
error: unimplemented divergent codegen found!
```

Measured across the family, because which ones is the difference between a
workaround and a superstition:

| builtin | divergent codegen |
|---|---|
| `floorf`, `ceilf`, `truncf`, `roundf`, `rintf` | **fails** |
| `nearbyintf`, `fabsf`, `sqrtf` | compiles |

The five that fail are the ones lowering to a float→int→float sequence with an
**explicit** rounding mode; `nearbyintf` uses the dynamic mode, lowers
differently, and survives. Nothing in the tree had ever needed a rounding
builtin in divergent device code, so the software texture sampler is the first
thing that could have found it.

The workaround is a conversion and a compare — `grx::tex_detail::floor_f` — and
it is correct only over the range a texture coordinate occupies, which is why it
is not offered as a general `floorf`. A kernel that needs one of these five on a
divergent value has to write it out.

Filed against the device toolchain, not GRXCP. Nothing here can fix it.

### 7.9 WMMA fragment shape — **HW, structural**

`nvcuda::wmma` fixes fragments at 16x16x16 (plus 32x8x16 and 8x32x16), and
every CUDA GPU with tensor cores has those shapes. GRX-G100's tile is
**derived** from the build — warp width, registers per fragment, input element
width — so it is neither 16x16x16 nor constant across configurations. The
configuration this was developed against gives **8 x 4 x 8** for fp16 in /
fp32 out; a wider warp gives something else again.

There is no honest way to paper over this at the fragment level. Emulating a
16x16x16 fragment on an 8x4x8 tile means loading four times the data per
fragment and issuing eight MMA steps behind the caller's back — a reasonable
thing for a *library* to do, and a bad thing for a fragment *type* to do,
because the register budget the caller is reasoning about silently multiplies.

So `grx::wmma::fragment` **checks** the shape it is declared with and refuses
to compile when it is not the shape this build provides. A ported kernel that
hardcodes 16 has to be edited; a kernel written against
`grx::wmma::tile<T>::m` / `::n` / `::k` follows the configuration by itself.
Absorbing the tiling difference is library-level work — grxBLAS — which is
where it belongs.

### 7.10 Static `__shared__` — **CLOSED: grxcc carves the slot**

CUDA's `__shared__ float tile[64];` needs the toolchain to carve a per-CTA slot
of local memory at link time. Nothing in this stack does that: the device link
script has no `.shared` output section, and the CTA's local-memory base is a
runtime value in `VX_CSR_CTA_LMEM_ADDR`, different for every CTA.

GRXCP used to define `__shared__` as `__attribute__((section(".shared")))`,
which compiled, ran, and put the array **in global memory** — the orphan
section landed in the ELF image. Nothing failed, because no kernel had used it
yet. The first one that did was the DXA gate, where the engine wrote to local
memory while the kernel read the symbol from the image; the tile came back as
the poison value it had been pre-filled with.

`__shared__` became `__attribute__((unavailable(...)))` — a compile error naming
the alternative, which was the honest replacement for a silent lie.

**That refusal is now lifted, because `grxcc` carves the slot.** The missing
piece was never a link-time section; it was somebody computing a per-kernel size
and a per-variable offset, and a source-to-source driver is in exactly the right
place to do it. `grxcc` collects a kernel's static declarations into one struct,
places it over the CTA's local-memory slot, and replaces each declaration with a
reference to a member:

```cpp
__shared__ float As[BLOCK][BLOCK];      // what the author wrote
auto& As = ((__grx_smem_k*)::grx::shared_memory<void>())->As;   // what compiles
```

The compiler computes every size and offset from the author's own declaration
text, so `float tile[TILE][TILE + 1]` works without `grxcc` knowing what `TILE`
is. `sizeof` the struct goes into the kernel descriptor's `static_smem`, which
`src/runtime/launch.cpp` has added to `lmem_size` since phase 1:

```cpp
info.lmem_size = (uint32_t)(shared + k.static_smem);
```

Nothing had ever set that field. Dynamic shared memory — `extern __shared__` —
lands after the static block, so a kernel with both gets both in that order.

Five of the eleven programs in `tests/cuda_samples` failed on this before it was
implemented, which is the measure of how central the construct is: a CUDA
tutorial reaches for a static `__shared__` tile in its second example.

**Still refused:** a `__shared__` inside a nested scope. `grxcc` hoists these
into one per-kernel block and cannot do that for a declaration whose scope is an
`if` or a loop body, so it is diagnosed rather than silently hoisted — silently
hoisting one would change its lifetime.

**Only through `grxcc`.** A kernel compiled by hand with `ci/build_kernel.sh`
sees the unavailable attribute, correctly: nothing in that path computes the
offsets.

### 7.11 Tensor maps are device slots, not values — **HW, structural**

CUDA's `CUtensorMap` is an opaque object the program owns and hands to a kernel
as an argument; each launch carries its own and nothing is shared. GRX-G100's
DXA descriptors live in the device, in `VX_DCR_DXA_DESC_COUNT` slots programmed
through config registers. Two consequences a port has to deal with:

* Slots are a **shared resource**. Two kernels needing different maps in one
  slot must not be in flight together, and no hardware will say otherwise.
  `grxTensorMapProgramAsync` is stream-ordered, so a single stream is
  predictable; two streams sharing a slot are racing.
* The engine's bus master **bypasses the MMU**, so a descriptor's base is a
  physical address. Where the device has virtual memory an ordinary allocation
  will not do, and `grxMallocPhysical` exists to produce one that will. GRXCP
  refuses the descriptor rather than programming an address the engine would
  misread.

Neither has a CUDA analogue, so neither can be hidden. Slot allocation is the
program's job, and it is visible in the API.

### 7.12 Tensor unit deadlocks on a second CTA — **SIMX ONLY: the RTL does not have it**

> **A note on attribution, because a commit elsewhere now claims this number.**
> GRX930's `3df215b` is titled "Fix tensor unit deadlock on second CTA (Gap
> 7.12)" and fixes a race in the c930 NPU's CSR command queue. That is a
> different defect in a different repository: 7.12 is `Core::issue` in the GPU's
> SimX, it is C++, and it remains open. Their change does not touch it. Verified
> the same day by building both sides of their commit and running the NPU queue
> directly — see `tests/repro/npu_cmd_queue/`.

`Core::issue` takes a CTA admission slot for **every** TCU micro-op that holds
the FU lock (guarded only by `VX_CFG_EXT_TCU_ENABLE`), while the matching
release lives inside `VX_CFG_TCU_WGMMA_ENABLE` and only fires for ops where
`tcu_is_wgmma()`. On the default configuration — tensor unit on, WGMMA off —
plain WMMA acquires the slot and nothing ever releases it, so the first CTA to
issue a tensor instruction owns the unit for the rest of the kernel and
`wgmma_cta_blocked()` stalls every other CTA at issue. One CTA is fine; two
never return.

Measured, not inferred: `tests/repro/tcu_multi_cta/` runs the same one-WMMA
kernel with a grid of one and a grid of two, in a child process under a
timeout. Tier 2 runs it as a **watch** — it reports whether the defect is still
present without hanging CI, and it will say so when it is fixed.

**Turning `VX_CFG_TCU_WGMMA_ENABLE` on does not fix it**, and that was tested
rather than assumed: a sysroot rebuilt with the flag set still deadlocks. The
release has two conditions and the compile-time flag is only one of them — the
retiring op must also *be* a WGMMA op, which a kernel issuing plain WMMA never
is. Worth stating plainly, because the flag is the obvious thing to try and it
sends whoever fixes this to the wrong line.

The fix is to make acquire and release symmetric. Until it lands, grxBLAS's
tensor GEMM is a **persistent single-CTA kernel**: one block, warps walking the
output tiles. On a one-SM configuration that costs nothing; anywhere else it is
a ceiling, and it comes out the day the watch turns green.

### THE RTL DOES NOT HAVE THIS DEFECT

Measured the day `rtlsim` first ran (7.36). Same repro, same `.vxbin`, two
backends whose ISA flags, warp count and TCU settings are now identical
(`0x63380901128`, 16 warps, TCU and DXA on):

```
simx      one CTA: completes    two CTAs: DEADLOCK
rtlsim    one CTA: completes    two CTAs: completes
```

Which is coherent rather than surprising once stated: **everything 7.12
describes is SimX's C++.** `Core::issue` and `tcu_unit.cpp` are the functional
model. The RTL is a different implementation of the same architecture and was
never obliged to share the model's bookkeeping bug. Nobody could tell, because
nobody had run the RTL.

The confound was checked before this was believed. A launch that completes
proves nothing if the tensor instruction never executed, so: `test_grxblas_ex`
— the fp16 and int8 tensor GEMM gate, exact against an integer reference —
**passes on `rtlsim` with 0 failures.** The TCU is issuing WMMA and computing
correctly there. The repro's own criterion is also stronger than liveness: the
child returns the status of `grxDeviceSynchronize`, so a launch that failed
would report a status rather than "completes".

**What this does NOT license.** The single-CTA workaround should not come out on
the strength of this alone, and removing it here would not move a number anyway:
both backends in reach are `NUM_CORES=1`, and grxblas.cpp's own comment is right
that on one SM the workaround costs nothing — the single CTA already takes all
16 warp slots of the only core. The roadmap's phase 3 note calls the ratio "a
fact about how little of the core the single-CTA workaround lets it use", and on
a one-SM part that sentence is the loose one: the workaround is not what caps
2.74× there. Where it is a ceiling is multi-SM, and neither backend here has a
second SM to prove it on.

So the actionable outputs are narrower than they first look, and worth stating
separately:

1. **For the GRXGPU team:** the defect is in the model, not the design. That
   changes who fixes it and where they look.
2. **For us:** the workaround's cost is unmeasured, because it is zero on every
   configuration we can currently run. Measuring it needs an `rtlsim` built with
   `NUM_CORES > 1`.
3. **For the watch:** `tests/repro/tcu_multi_cta/main.cpp` printed "THE DEFECT IS
   FIXED" on a pass. That is one of two things it cannot distinguish from a
   single run — repaired, or never present — and the second is what happened. It
   now names the backend that answered and says the verdict applies to that
   backend only. **A watch that reports a conclusion it has not earned is worse
   than one that reports less.**

### 7.13 One device module at a time — **TOOLCHAIN**

Every `.vxbin` is linked at the same fixed load address (`STARTUP_ADDR`), so
loading a second module fails with an address overlap. CUDA programs routinely
hold several modules open; here a program gets one unless someone hand-assigns
link addresses.

That is why `src/libs/grxblas/kernels/all.cpp` exists: a library offering both
`grxblasSgemm` and `grxblasGemmEx` cannot ship them as separate modules. Found
by trying, when the second `grxModuleLoad` returned "address range overlaps
with existing allocation".

**Across libraries it is worse, and the obvious fix does not finish the job.**
grxDNN made this bite between libraries rather than inside one: a transformer
layer calls grxBLAS for the GEMM and grxDNN for the norms, in one process, so
the second library to initialise fails to load its kernels. `src/libs/
kernels_all.cpp` answers that with one image carrying both libraries' entry
points — and with that image built and both libraries pointed at it, grxDNN
*still* failed:

```
Error: address range overlaps with existing allocation -
  requested=[0x180000000-0x180002000], existing=[0x180000000, 0x180002000]
```

The same file collides with itself. Each library calls `grxModuleLoad`
independently — neither knows the other exists — and the second call asks for a
range the first is already holding. Sharing the image removes the *different*
images; it does nothing about the second load of the *same* one.

So the runtime counts references: `load_module_tracked` compares the incoming
bytes against every module already resident on the device and, on a match, hands
back the resident one with its count raised; `grxModuleUnload` releases the
driver handle only when the count reaches zero. Identity is the full post-patch
image rather than the path, so a rebuild between two loads is correctly a
different module, and a sanitized load never shares with an unsanitized one.

Both halves are load-bearing and both have been watched failing.
`tests/libs/test_libs_together.cpp` is the gate; `ci/run_real.sh` runs it twice,
once against the shared image and once against a directory holding two separate
per-library images, where it must fail. Ablating the reference count in
`grxModuleUnload` fails exactly one case — the one where grxBLAS is destroyed
while grxDNN is still using the module — which is the failure a fix that unloads
to make room would ship with.

The real fix is still relocatable device images. A cheaper one is a per-module
link address, which the toolchain already accepts as a `--defsym`. The reference
counting stays useful either way: it is what `cuModuleLoad` does with a file
already loaded in the context.

**Investigated 2026-11-20: the loader cannot rebase, and a per-module base needs
nothing from it.** Read from the GRX-G100 sources, not measured — nothing below
was run on `simx` or `rtlsim`, and that limit applies to every sentence.

1. **A `.vxbin` carries no relocation information.** vxbin.py packs the linked
   ELF with `objcopy -O binary`, and link64.ld discards `.rela.*`, `.dynsym`,
   `.dynstr`, `.dynamic` and `.interp` in its `/DISCARD/` block. On the device
   side `Module::load_bytes` reads `min_vma` and `max_vma` from the header,
   reserves that range, uploads the payload and zeroes the tail; it never sees
   an ELF. So "rebase in the loader" is not a mapping change — there is nothing
   in the file to rebase with, and the information was thrown away at link time.

2. **The base is already a per-launch value.** The launch descriptor writes
   `VX_DCR_KMU_STARTUP_ADDR0/1` from the module's `base_address()` and
   `VX_DCR_KMU_KERNEL_ENTRY0/1` from the kernel's `pc()`, 64 bits each, once per
   launch. Nothing between `grxModuleLoad` and the KMU assumes `STARTUP_ADDR`.

Together those say the cheap answer is also the only cheap one: **an image can
be linked at any base and loaded there, provided it was linked for that base.**
`--defsym=STARTUP_ADDR` is a link-time decision, so the absolute addresses an
image does contain — `.init_array` entries, since the kernel build passes
`-DNEED_INITFINI`, and jump tables — are *correct* at that base. They are
exactly why a load-time rebase would be expensive, and they cost nothing when
the base is fixed before the link. The CTA prologue is base-independent for its
own part: `la gp`, `la tp, _end` and the per-kernel `lla s11, <kernel>` stub are
auipc-relative, the stack is the system region at `0x1FFFF0000`, and each hart's
TLS image sits after the image's own `_end`.

What it takes is bookkeeping, and all of it is in this repository:

- **A base allocator, with a ceiling that the address-space size overstates.**
  Device address space is `[0x10000, 0x200000000)` — `ALLOC_BASE_ADDR` to 8 GB —
  with today's single image at `0x180000000`, which leaves the low 6 GB to
  buffers. The region *above* the image base is not 2 GB of slots: the top of
  the address space is spoken for by the stack. `VX_MEM_STACK_BASE_ADDR` is
  `0x1FFFF0000`, so 1 MiB slots from `0x180000000` stop at **2047**, ending at
  `0x1FFF00000` with 960 KiB to spare — not 2048, and not a round 2 GiB.
  `MemoryAllocator::findNextAddress` fills the lowest gap, so a reserved image
  splits the pool rather than colliding with it: allocations stop below an image
  and resume above it.

  **2047 is the count below the stack base, not the count that is safe.** The
  per-hart stacks descend from that base rather than sitting above it:
  `sp = VX_MEM_STACK_BASE_ADDR - hartid << VX_MEM_STACK_LOG2_SIZE`, one 8 KiB
  image per hart, with `MHARTID` = `(core * warps + warp) * threads + thread`. On
  the baseline configuration that is 8 clusters × 16 cores × 4 warps × 4 threads =
  2048 harts, so 16 MiB of stack, which is the last 16 slots: **2031**, and on
  that configuration the fit is exact with nothing left over. A slot policy has
  to end its region at `VX_MEM_STACK_BASE_ADDR - harts × 8 KiB` and recompute per
  configuration, because the hart count is a build-time number: a build with
  fewer warps or threads per core moves the stack floor down and adds slots, and
  the reverse takes them away.

  Nothing in the driver fences that off, which is the reason the policy has to.
  `global_mem_` spans `[0x10000, 0x200000000)`, and the only ranges the device
  carves out of it are the pinned slab and the page-table region; the stack is
  not reserved at all, so `reserve` happily accepts an image there and the next
  launch's stack writes over it. A collision with the stack is not an overlap
  error — it is silent corruption with a live stack on top.

  Under VM the low end has its own cliff, which is a reason to keep slots high
  rather than grow them up from the bottom: the page-table region is
  `[0xF0000000, 0xF2000000)` — 32 MiB at 3.75 GiB — and `mem_reserve`
  identity-maps every image through it. A 6 GiB-upward policy clears both that
  region and the 4 GiB virtual-address cap; a policy starting low would have to
  step around the page tables and the 256 MiB pinned slab at the allocator base.

  The policy exists at build time as `--slot N` in `ci/build_kernel.sh`. The
  runtime has no equivalent for an image that arrives at run time, which is the
  piece a CUDA front end will own: it links the module itself, so it can choose a
  base then.

- **A fit check at build time — written.** `ci/build_kernel.sh` reads `min_vma`
  and `max_vma` back out of the packed header rather than trusting the flag it
  passed, and refuses an image that did not link where `--slot` asked, that
  overruns its 1 MiB slot, or that ends above the stack floor. The floor is
  `VX_MEM_STACK_BASE_ADDR` minus one 8 KiB image per hart, with the hart count
  taken from the same device configuration the kernel was compiled against: on
  the baseline configuration it prints `0x1feff0000` and 2031 slots below it,
  which is the ceiling above rather than a second opinion about it.

- **A collision error that names the cause — still open.** A base collision
  reaches the caller as `grxErrorInvalidValue` — `map_result` of
  `VX_ERR_INVALID_VALUE` — behind a driver `printf` on stdout. That is the same
  answer as a corrupt image, which is why this gap was first read as "the second
  library cannot find its kernels". The new test says the right thing in its own
  failure message and prints the `od` command that shows the two headers, but a
  diagnostic in a test is not a diagnostic in the API.

- **A rebuilt negative control — written.** `ci/run_real.sh` now builds its two
  per-library images into slot 0 on purpose, so the cross-library control still
  fails for the reason it names, and a new TWO-MODULE gate runs
  `tests/libs/test_two_modules.cpp` twice: once with two builds of one kernel at
  slots 0 and 1, which must pass with the launches interleaved and the numbers
  gated, and once with both builds at slot 0, which must be refused with the
  overlap. The two runs differ only in `--slot`, which is what makes the pass
  evidence about bases. The two builds carry different `TWOMOD_SCALE` and
  `TWOMOD_BIAS` for a reason worth keeping: two images of the same code give the
  same numbers, so a test that lost the first image to the second's load — or
  that ran one image twice — would pass on correct-looking arithmetic.

**None of this has run.** The machine that wrote it has no device toolchain and
no configured GRX-G100 build, so the images were never linked at a second base
and the gate has never been executed. It is written, not passed; the Z1 exit gate
in `docs/designs/zluda_investigation_plan.md` is what its pass would satisfy, and
that gate is open.

What it does not fix: an image built by somebody else, at a base they chose,
cannot be moved. That is fine for our own libraries and fine for a CUDA front end
that owns its link, and not fine for a prebuilt third-party `.vxbin`, which stays
one-per-address until the loader learns to relocate. That is a proposal for
`grxgpu/docs/proposals/`, and it is five changes rather than one: stop discarding
the relocation sections, link something the loader can finish (ET_DYN or a
partial object), carry a symbol table for entries instead of only kernel PCs,
apply the relocations to a host copy in `Module::load_bytes` before the DMA, and
add a base allocator inside the runtime. Worth writing down; not worth doing
before a per-module base has been tried, because the per-module base needs none
of it.

The one thing this investigation cannot establish from source is whether the KMU
accepts a startup PC away from `0x180000000`. The register pair is 64-bit, so the
contract says yes; only a run on `simx` and `rtlsim` says it in fact.

### 7.14 DXA pads outer dimensions only — **HW / DOC, sharp edge**

A tile that overhangs the array is padded with the descriptor's fill value
along the **outer** dimensions, and **not** along dimension 0: there the engine
reads straight past `size0` into whatever memory follows. Measured in
`tests/kernels/dxa/`; the gate asserts both halves so the asymmetry cannot
change unnoticed.

It mattered more than it looked. The tensor GEMM's ragged-`k` case used to be
exact only because `k` was an outer dimension of the **A** descriptor, so A's
tail came back zeroed and every tail term was `0 * whatever-B-picked-up`. That
is an accident of one transpose combination, and transposing an operand moves
`k` between dimension 0 and the outer dimension:

| | A's `k` | B's `k` | tail product |
|---|---|---|---|
| NN | outer, zeroed | dim 0, garbage | `0 * garbage` |
| NT | outer, zeroed | outer, zeroed | `0 * 0` |
| TT | dim 0, garbage | outer, zeroed | `garbage * 0` |
| **TN** | dim 0, garbage | dim 0, garbage | **garbage** |

So `grxblasGemmEx` no longer inherits its correctness from whichever operand
happened to be padded: `kernels/hgemm_tcu.cpp` zeroes the staged tail itself on
the one step that can overhang. It costs a few stores out of `k_steps`, and it
makes all four combinations exact for their own reason. Verified in the
direction that matters — with the zeroing removed, exactly the TN ragged-`k`
cases fail and the other three stay correct, which is what the table predicts.

`grxTensorMapProgramAsync` sizes its bounds check for a full edge tile, so the
unchecked overhang cannot reach outside the caller's allocation.

### 7.15 Out of scope for v1

Dynamic parallelism (no device-side launch path), CUDA graphs, IPC handles,
MPS, multi-process service, `cudaHostAlloc` write-combining hints, and
peer-to-peer copies. Each is listed so a port that needs one gets a clear
"no" instead of a mysterious failure.


### 7.16 Atomics: the toolchain says yes, the hardware says no — **HW / TOOLCHAIN, sharp edge**

CUDA's `atomicAdd` family now has a mapping, but it is gated on the build
flag and the failure mode is worth stating carefully because it is so
unpleasant.

The device compiles `-march=rv64imafd`. The **a** in there is the RISC-V atomic
extension, so clang will lower a `std::atomic`, a `__atomic_fetch_add`, or an
`__sync_*` builtin to an AMO instruction without a word of complaint. A
GRX-G100 built with `VX_CFG_EXT_A_ENABLED` off — which is this configuration —
decodes that instruction, routes it to the LSU, and calls `std::abort()` in the
simulator. No message, no line, no trace: the process is gone, and nothing in
the stack has said the word "atomic".

That is exactly how grx-sanitize's first draft died. It counted findings with
`__atomic_fetch_add` on a device-memory word, and the first planted
out-of-bounds write aborted the simulator instead of being reported. The
sanitizer now indexes its report table by grid-linear thread instead — one slot
per thread, one writer per slot, no atomic anywhere.

Two consequences, both live:

- **`grxDeviceProp_t::capabilities` carries `GRX_CAP_GLOBAL_ATOMICS`,** set from
  the device's own `misa` A bit via `VX_CAPS_ISA_FLAGS`. `grx-smi` prints it as
  `atomics`. Anything that wants an atomic must ask, and on this configuration
  the answer is no.
- **`grx_atomic.h` is written and gated on `VX_CFG_EXT_A_ENABLED`.** When the
  flag is 0, each atomic is declared with `__attribute__((unavailable))` and a
  message naming the device, not an `#error` for the whole file: a file that
  never calls one still compiles. When the flag is 1, the integer forms are
  AMOs and float `atomicAdd` is a CAS loop, because RISC-V has no
  floating-point AMO. The header closes the accidental path; raw `__atomic_*`
  and `std::atomic` stay the caller's risk.

The mismatch itself is fixable upstream — the kernel `-march` string should
follow `VX_CFG_EXT_A_ENABLED` rather than always claiming **a** — and until it
does, the compiler will keep offering a rope the hardware does not have.
### 7.17 The grid barrier is cluster-scoped — **HW, structural**

`this_grid().sync()` is a grid-wide rendezvous in CUDA. On GRX-G100 the
hardware barrier that implements it releases per **cluster**, and that is not a
detail a header can paper over.

The mechanism has two stages. A core's barrier unit waits until every one of
its active warps has arrived, then forwards a single arrival to its cluster.
The cluster releases when the arrivals equal the participant count — and there
is no stage above the cluster. `Cluster::global_barrier_arrive` masks the
arriving core id by `cores_per_cluster` and compares against a mask that only
has that many bits.

Three consequences, all live:

- **On a single-cluster device the barrier is exactly a grid barrier**, and
  `grx::cg::grid_group::sync()` is the real thing. The configuration this was
  developed against has one cluster, and `tests/kernels/cg/` exercises the
  barrier there with a control that fails without it.
- **On a multi-cluster device there is nothing to implement a grid barrier
  with.** `sync()` is `__attribute__((unavailable))` rather than a call that
  hangs, and the message points at `this_cluster()` or separate launches.
- **The participant count is cores per cluster, not cores.**
  `VX_CSR_NUM_CORES` reports `VX_CFG_NUM_CORES * VX_CFG_NUM_CLUSTERS` — the
  device total — and passing it to `vortex::gbarrier` waits for arrivals the
  cluster's mask cannot represent. The compile-time `VX_CFG_NUM_CORES` is the
  per-cluster figure and the correct one.

A cooperative launch must therefore put at least one block on **every** core:
a core with no active warps never forwards an arrival and the cluster waits
forever. `grxLaunchCooperativeKernel` and `grxLaunchCooperativeFunction` refuse
a grid smaller than the machine as well as one too large to be resident —
which is worth knowing, because a grid smaller than the machine is exactly the
shape a first test tends to have.

### 7.18 `map_shared_rank` has no stride to work from — **HW/DOC**

A cluster's CTAs land in consecutive fixed-stride local-memory slots, so a
peer's shared-memory base is `base + delta * stride` and distributed shared
memory is genuinely available. The kernel just cannot compute it:
`VX_CSR_CTA_LMEM_ADDR` gives this CTA's base and there is no companion register
for the stride, which the dispatcher derives from the launch's `lmem_size`
rounded up to the cache-line granule.

So `grx::cg::cluster_group::map_shared_rank(addr, rank)` — the CUDA spelling —
is unavailable, and the three-argument form takes the stride the caller already
knows. Guessing it would read another CTA's memory silently, which is why the
argument is required rather than defaulted.

The fix is a one-register addition on the device side: expose the per-CTA LMEM
stride the way `VX_CSR_CTA_LMEM_ADDR` exposes the base.

### 7.19 The tensor unit's type set is a build option — and this entry was wrong about bf16 — **CONFIG / SW**

The roadmap's phase 3 line says "GEMM (fp32/fp16/bf16/int8)". This entry used to
say two thirds of that was wrong about the hardware. One third of *that* was
wrong, and the error is worth keeping visible because of how it was made.

**bf16 exists. This entry said it did not.** The original claim was:

> **bf16 does not exist.** There is no `VX_CFG_TCU_BF16` knob to enable, in any
> configuration — the tensor unit's type list is fp16, tf32, fp8, fp4, int8,
> int4 and the MX formats. bf16 is not switched off, it is absent.

The evidence for that was the absence of a knob in `VX_config.toml`, and the
inference from "no switch" to "no thing" is the entire mistake. Measured since,
in both models:

| layer | bf16 | evidence |
|---|---|---|
| SimX | yes | `FEDP<vt::bf16, vt::fp32>` and `FEDP<vt::bf16, vt::bf16>`, reached from the format dispatch in `sim/simx/tcu/tcu_unit.cpp` on `vt::bf16::id`, behind no `ifdef` |
| RTL, TFR | yes | `TCU_BF16_ID` case arms in `VX_tcu_tfr_mul_f16.sv`, `VX_tcu_tfr_lane_mask.sv`, `VX_tcu_tfr_mul_join.sv` |
| RTL, fpnew | yes | `mult_result_bf16` in `VX_tcu_fedp_fpnew.sv` |
| c930 NPU | yes | `i_precision` mode 3 |

There is no `VX_CFG_TCU_BF16_ENABLE` **because none is needed**. The bf16 case
arms live inside `VX_tcu_tfr_mul_f16.sv`, which is the module
`VX_tcu_tfr_shared_mul.sv` instantiates under `` `ifdef VX_CFG_TCU_FP16_ENABLE ``.
bf16 is therefore present in every build where fp16 is — including every build
this project makes, which pass `-DVX_CFG_TCU_FP16_ENABLE`. grxgpu has since run
a bf16 SGEMM end to end (`05a3d84c0`, K=64 and K=512) with no knob and no NPU.

What is actually missing is three pieces of our own software: a bit in
`grxblasTensorType_t`, a line in `hgemm_tcu.cpp` reporting it, and a path
through `grxblasGemmEx`. None of it is hardware and none of it is on anyone's
critical path.

**The method failure, since it is the reusable part.** The instrument used was
the configuration schema, and a schema lists what can be *asked for*, not what
is *built*. The project already owns the right instrument for this exact
question — `hgemm_tcu_shape` asks the device — and it was not used. A capability
can be absent from the product while present in the silicon; those are two
different findings and this entry collapsed them.

**int8 exists but is a build-time choice.** `VX_CFG_TCU_INT8_ENABLE` is off in
the sysroot this project builds against, along with tf32, fp8, fp4, int4,
WGMMA and the sparse variants. A different sysroot of the same hardware would
answer differently, which means no host-side table can be right.

So the answer comes from the device. `hgemm_tcu_shape` — the kernel that
already reports the WMMA tile shape, for exactly the same reason — also reports
the enabled type set, and `grxblasGetTensorTypes` returns it. `grxblasGemmEx`
refusing a type it cannot do now says which types the device *does* accept
rather than only "not supported", because a caller told "no" without being told
what "yes" would look like tends to conclude the whole tensor path is missing.

The consequence for the roadmap: int8 GEMM is implementable but needs a sysroot
built with the flag, and it cannot be gated until one exists. **bf16 GEMM is
implementable today** on the sysroot we already build, and is un-struck — open
and unimplemented, not absent. It stays unimplemented in this entry rather than
being claimed, because nothing here has yet watched a bf16 GEMM produce a
correct answer through `grxblasGemmEx`; the enum bit goes in when that runs.

### 7.20 `__syncthreads()` does not survive divergence — **TOOLCHAIN, silent deadlock**

`vx_barrier()` in `sw/kernel/include/vx_intrinsics.h` is

```c
__asm__ volatile (".insn r %0, 4, 0, x0, %1, %2" :: "i"(RISCV_CUSTOM0),
                  "r"(barried_id), "r"(num_warps) : "memory");
```

and `__syncthreads()` in `vx_spawn2.h` is that and nothing else. `volatile`
means the barrier may not be deleted and may not be reordered against other
volatile operations. It does **not** mean the barrier may not be **duplicated**.
LLVM spells that with the `convergent` and `noduplicate` function attributes,
and an asm statement carries neither.

So at `-O3` the optimizer tail-duplicates the block holding the barrier into
both arms of a preceding divergent branch. From

```c
if (i < n) s[t] = in[i];
__syncthreads();
if (i < n) out[i] = s[blockDim.x - 1 - t];
```

VOLT emits

```
vx_split_n a0, a7          # diverge on (i < n)
beqz  a7, .else
  ... ; vx_bar a5, a7      # copy 1
  j .join
.else:
  vx_bar a1, a2            # copy 2
.join:
vx_join a0
```

On a split/join reconvergence stack a **diverged** warp executes both arms, so
it arrives at the barrier **twice**. A CTA of two warps then posts three
arrivals against a barrier expecting two: the first two release, and the third
opens a generation nobody will ever join. The kernel hangs, with no error, no
diagnostic, and no wrong answer to notice.

**Why it stayed hidden for three phases.** The extra arrival needs a warp to
actually diverge *and* needs more than one warp per CTA — a single-warp CTA's
barrier is satisfied by its own first arrival. Every GRXCP kernel gate before
phase 4 launched one warp per CTA over a grid that divided evenly. The first
program `grxcc` ever compiled had a ragged tail and two warps per CTA, and hung.
The failure is data-dependent: the same kernel passes on `n = 48` and hangs on
`n = 43`.

**What GRXCP does.** `include/grx/device/grx_device.h` `#undef`s the upstream
`__syncthreads()` and redefines it over a wrapper marked
`convergent, noduplicate`; `grx_cg.h` routes `cluster_group::sync()` and
`grid_group::sync()` through the same wrapper for `vortex::group_barrier` and
`vortex::gbarrier`. Measured by counting `vx_bar` in the kernel above:

| attributes on the wrapper | `vx_bar` in the kernel |
|---|---|
| *(none)* | **2** — the bug |
| `convergent` | 1 |
| `noduplicate` | 1 |
| `noinline, convergent, noduplicate` | 1 |

Either attribute alone is sufficient on this compiler; both are kept because
which one a future optimizer respects is not a promise anyone has made.
`noinline` is not what makes it work — the wrapper is inlined anyway at `-O3`.

**This fixes GRXCP's kernels, not the tree.** Anything else calling
`vx_barrier`, `vx_barrier_arrive` or `vx_barrier_wait` through the upstream
headers has the same exposure, including `vortex::barrier` used directly.
`tests/repro/barrier_duplication/` runs both spellings — GRXCP's must pass, and
upstream's is expected to deadlock under a timeout — so CI reports the day it is
fixed. The upstream fix is the same three words on `vx_barrier` and friends, so
callers do not each have to know.

### 7.21 `numRegs` is a fact about the code, not an occupancy input — **SEMANTIC**

`grxFuncGetAttributes.numRegs` reported -1 from phase 1 to phase 4, because
nothing in the toolchain emitted a per-kernel register count: there is no
`ptxas -v` here to print one, and the `.vxbin` footer carries entry points and
nothing else.

It is now a number, measured rather than declared. `grxcc` disassembles the
device ELF it just built, walks each kernel's reachable call graph, and counts
distinct architectural registers. The definition is narrow, and worth stating
because a CUDA programmer will assume the CUDA one:

- Integer and floating-point registers are counted **together**. A GRX-G100
  thread has one file of each, and CUDA's single number has nowhere to put two.
- `x0` (`zero`) is excluded. It is a wire, not storage.
- The count covers the entry point and everything reachable from it by a
  **direct** call.
- An **indirect** call (`jalr`), or a direct call to a symbol not in the image,
  makes the count unknowable, and the kernel reports **-1** rather than a lower
  bound dressed up as a measurement.
- A module loaded from a `.vxbin` that `grxcc` did not build reports -1, because
  nobody measured it. The gate checks that too — the sentinel has to keep
  working after the number arrives, or "unmeasured" quietly becomes "zero".

**What it does not do.** On CUDA hardware, register count bounds occupancy: the
SM's register file is a shared budget and a hungry kernel fits fewer blocks.
Here it does not. `resident_blocks_per_sm` in `src/runtime/launch.cpp` bounds
occupancy by warp slots, CTA slots and shared memory, and deliberately has no
register term, because the CTA dispatcher does not gate admission on register
count. A register bound added to look familiar would report an occupancy the
hardware does not enforce.

The same asymmetry gives `__launch_bounds__` a split answer:

| argument | CUDA | GRXCP |
|---|---|---|
| `maxThreadsPerBlock` | caps the block, informs the compiler | **enforced** — a larger block is `grxErrorLaunchOutOfResources`, and `grxFuncGetAttributes` reports the bound |
| `minBlocksPerMultiprocessor` | asks the compiler to spill until N blocks fit | **nothing to do** — occupancy has no register term, so there is nothing to trade against |

`grxcc` emits a note on the second rather than accepting it silently, because an
author who wrote it is expecting a spill that will not happen. The maximum is
kept as the **source expression** the author wrote, not a parsed integer:
`__launch_bounds__(kBlock * 2)` is legal CUDA, `grxcc` has no constant
evaluator, and the host compiler does. Same principle as `grx_launch_shim.h`'s
`as_dim` overloads — hand the job to the compiler that already has the answer.

### 7.22 What a CUDA file gets without asking — **COMPAT SURFACE**

A `.cu` file writes `__shfl_down_sync`, `cooperative_groups::reduce`,
`atomicAdd`, `warpSize` and `fabsf` without including anything for them: the
CUDA frontend and `cuda_runtime.h` supply those names. `grxcc` has no frontend,
so it supplies them itself, and the list is not a convenience — it is the
difference between "compiles unmodified" and "compiles after you add four
includes".

The device pass includes `grx_device.h`, `grx_warp.h`, `grx_cg.h` and
`grx_atomic.h`. It does **not** include `grx_wmma.h`, `grx_pipeline.h` or
`grx_cycles.h`: those are GRX APIs with no CUDA spelling a source file would
already be using, so including them would only slow every device compile down.

Three things had to be built for this to hold, and each was found by a sample
rather than predicted:

**`grx_cuda_compat.h` includes `<math.h>`,** because `cuda_runtime.h` does. Three
samples call `fabsf` without including `<cmath>`, and they are right to.

**`<cooperative_groups.h>` and `<cooperative_groups/reduce.h>` exist,** as
forwarding headers onto `grx_cg.h` — which already ends with
`namespace cooperative_groups = grx::cg;`, so nothing is papered over and the
documented differences (tile width, grid-barrier scope, `map_shared_rank`) apply
unchanged. They are guarded to the device pass: `grx_cg.h` bottoms out in the
CTA CSRs, and the host half of the same file must still compile. The host gets
an empty `namespace cooperative_groups {}`, which is enough to make a file-scope
`namespace cg = cooperative_groups;` legal — the actual uses are inside kernel
bodies, which the host pass replaces with launch stubs. That is CUDA's
`__CUDA_ARCH__` fence with grxcc's spelling.

**`grx_device.h` includes `<cstdio>` and `<cassert>` before defining `printf`
and `assert` as macros.** The macros are what let a kernel call them; they also
poison the standard headers if those are parsed afterwards:

```
cstdio:127:11: error: no member named 'printf' in the global namespace
```

`grxcc` used to dodge that by choosing where to insert the header, and the dodge
worked only while `grxcc` controlled the order. It does not: a file writing
`#include <cooperative_groups.h>` above `#include <cstdio>` pulls the device
header in through the first and hits the poison on the second. Pulling the
standard headers in first makes the ordering irrelevant — a later `#include
<cstdio>` is a no-op, so there is nothing left to poison.

`warpSize` is an object with a single `operator int()`, not a macro. It is also
a member of `grxDeviceProp_t`, and a macro would rewrite `prop.warpSize` in any
translation unit that saw both. One conversion operator and not two, because
`threadIdx.x` is itself a struct with a user-defined conversion and two
candidates on the other side make `threadIdx.x % warpSize` ambiguous.

`__device__`-only functions are dropped from the host pass, the way `nvcc` drops
them. Without that, a device helper above the kernels reaches a host compiler
that has never heard of `warpSize` or `__shfl_down_sync`.

### 7.23 `cudaMemcpyToSymbol` works for `__constant__` and refuses `__device__` — **DRV, structural**

CUDA's `cudaMemcpyToSymbol(c_filter, taps, sizeof(taps))` takes the HOST address
of a `__constant__` variable and writes the device one. GRXCP now does that, and
the shape of what it does not do is forced by one measured fact.

**The driver gives the host no handle for a loaded module's memory.** After
`vx_module_load_bytes`, `vx_buffer_reserve` over any address inside the image
answers:

```
address range overlaps with existing allocation -
requested=[0x1800017e0-0x1800027e0], existing=[0x180000000, 0x180002000]
```

So there is no way to write a symbol where it lives. What the runtime does
instead is edit **its own copy of the image** — `grxcc` embeds the fat binary as
a `const` array, and `__grxRegisterFatBinary` copies it to a writable buffer for
exactly this reason — and then reload the module.

That divides the feature cleanly:

| | write | read back |
|---|---|---|
| `__constant__` | patch the image; reload if already loaded | **exact** — the device cannot write it, so the host copy is authoritative |
| `__device__` | patch the image; reload if already loaded | **refused** — a kernel can write it, and nothing here can see what it wrote |

Returning the host copy for a `__device__` symbol would answer with the value it
had before the kernel ran. That is a wrong answer rather than a missing feature,
so `grxMemcpyFromSymbol` returns `grxErrorNotSupported` and says why.

**`grxcc` supplies the link.** A declaration gives it a name; only the linker
knows the address and the size, so after the device compile `grxcc` reads them
out of the ELF with `llvm-nm` and registers them against the host stand-in's
address. A variable that no kernel references is dropped by `--gc-sections` and
is not in the table — `grxcc` warns, and `grxMemcpyToSymbol` on it reports
`grxErrorInvalidSymbol`, which is the truth: there is no device symbol.

**The cost is a module reload**, and it is worth knowing where it falls. A write
before the first launch is free — the module has not been loaded, so patching
the image is all there is to do, and that is where a CUDA program sets its
constants. A write afterwards releases every kernel handle from that image and
reloads it on the next launch. `tests/cuda_samples/12_constant_memory.cu` does
both, and the second was watched failing with the invalidation removed: the
first write still landed and the second silently did not.

`grxGetSymbolAddress` returns the link address, which is where the loader puts
it. It is usable as a kernel argument and **not** usable with `grxMemcpy`, which
refuses an address its allocation map does not own — and the map cannot own this
one, which is the same fact this section opened with.

This also gives §7.2's `__constant__` its point. The lowering is still read-only
global memory with no broadcast path, and `constantMemoryIsGlobal` still reports
that — but the variable is now reachable from the host, which is what made
`__constant__` worth writing in the first place.

---

### 7.26 The c930 NPU's `MAX_N` is a buffer size, not a hardware maximum — **HW / DOC, sharp edge**

The GRX930 team's architecture document now carries a grxcp integration guide,
and it tabulates the NPU's limits for this backend to build against. One row is
mislabelled, and it is the row that would have made us report a hardware limit
that does not exist:

| Parameter | SoC instantiates | the table's "NPU core max" | what the RTL does with it |
|---|---|---|---|
| MAX_M | 8 | 64 | sizes `c_mem[0:MAX_M*MAX_N-1]` |
| MAX_K | 16 | 256 | sizes `b_mem[0:MAX_K*MAX_N-1]` |
| **MAX_N** | **12** | **8** | sizes both — and 12 > 8 on its own row |

`MAX_N` appears three times in the NPU core: it sizes `b_mem`, it sizes `c_mem`,
and it is the bound in the legality check `(i_dim_n >= 1) && (i_dim_n <= MAX_N)`.
It is not a structural cap. The note beside it — that N is limited to one column
tile unless N-tiling is used — is wrong in both halves. N-tiling is not optional
in that core, it is unconditional (`num_n_tiles = (i_dim_n + NUM_COLS - 1) /
NUM_COLS`, `n_base = nt_reg * NUM_COLS`), and the SoC already instantiates
`MAX_N = 12` against `NUM_COLS = 4`, which is three column tiles and is exactly
the case the note says needs something extra.

So 8 is the core's DEFAULT, sitting in a column headed "max".

WHY IT IS IN THIS REGISTER AND NOT A BUG REPORT. AGENTS.md forbids fabricated
capability and requires every limit we publish to be one the hardware has. The
same guide asks — correctly — that this backend's decision logic be gated
against the register map rather than against a green simx run. A backend that
took that row at face value would cap N at 8 and report the cap through a device
property. That property would be fiction, and fiction sourced from a document is
the hardest kind to catch later.

NOT CONFIRMED ON HARDWARE. This is read off the RTL, not run: Verilator is not
installed here, so "N = 12 computes correctly" is unverified on this side. The
GRX930 checkout now ships a standalone NPU DPI model and a C++ DPI harness,
which is what could settle it. Until something runs, this entry says what the
source says and no more.

**ANSWERED, and the reading was right.** The GRX930 team's architecture document
now opens its limits section with "MAX_M, MAX_N, MAX_K are buffer sizes, not
hard computational limits" -- they size the on-chip A/B/C SRAM, and a runtime
dimension must be no larger only because the buffer is statically allocated. The
note claiming N was capped at one column tile unless N-tiling was used is gone.
They added BRAM cost formulas per buffer and an external tiling guide for
dimensions that exceed the parameters.

Two things follow for this backend, and they are bigger than the doc fix:

  * `NPU_C930_MAX_M/N/K` in `src/backends/npu_c930/npu_c930.h` are hardcoded to
    one SoC's synthesis defaults, 8 / 12 / 16. If they are buffer sizes chosen
    per FPGA, then a build against a different SoC has different limits and this
    header is wrong by construction rather than by drift. They should come from
    the device, and they are not reported through a device property at all
    today -- `populate_npu_properties` publishes no GEMM dimension limits, which
    AGENTS.md section 3 does not allow for a limit a caller can hit.
  * `npu_c930_gemm` REFUSES a GEMM that exceeds them. With the semantics settled
    that refusal is a missing feature rather than a correct guard: the caller's
    matrix is not too big for the hardware, it is too big for one invocation.
    Tiling it is the backend's job and the guide is now written.

Neither is done. Both are on the phase 7 list, and this entry is the record of
why they are not a doc fix.

STILL INCONSISTENT IN THE SAME TABLE, and worth one message rather than a gap:
the column is still headed "NPU core max" with MAX_N = 8 on a row whose SoC
column says 12. The paragraph above it now explains the semantics, so a careful
reader is no longer misled -- but the row still asserts a maximum smaller than a
shipped instantiation. The build-commands block a section later still carries
`# Full SoC Verilator model (needs DDR init fix)` in a section whose own status
table was updated to Complete.

Stale in the same guide, and noted here because it is the piece that would let
us run the check above: its RTLSIM table lists the Verilator DDR init issue as
open and prescribes replacing the 2-D banked array with a flat 1-D one. The
Verilator DDR stub already declares `logic [7:0] mem [0:MEM_BYTES-1]`, in a
commit made after the one that wrote the guide.


### 7.27 `sgemm_4x4` loses every SIMT split/join when it gains one more live pointer — **TOOLCHAIN, silent wrong answer, mechanism now known**

Adding a fused bias to the sgemm epilogue — one `uint64_t` in the argument
struct, one conditional load, one add per output — makes `sgemm_4x4` produce
**nothing**. `sgemm`, `sgemm_rb`, `sgemm_2d` and `sgemm_4x2` are all correct
with the identical change.

This entry previously recorded the trigger and guessed at the cause. The cause
is now measured, and it is worse and more general than the guess.

### The mechanism: the compiler silently drops divergence handling

VOLT emits **zero** `vx_split` / `vx_join` instructions in the affected
instantiation. Every other kernel in the same translation unit keeps all of
theirs.

| kernel | accumulators | baseline | with the bias load |
|---|---|---|---|
| `sgemm` | — | 2 / 2 | 2 / 2 |
| `sgemm_rb` | — | 6 / 6 | 6 / 6 |
| `sgemm_2d` | 4 | 8 / 8 | 8 / 8 |
| **`sgemm_4x4`** | **16** | **22 / 22** | **0 / 0** |
| `sgemm_4x2` | 8 | 12 / 12 | 12 / 12 |

Twenty-two reconvergence pairs to none, from one added load. With no split, a
per-lane branch is a scalar branch and the whole warp follows one lane's
decision.

### Which is why it only fails when a branch actually diverges

`micro_tile_body`'s outer guard is `idx < row_blocks * col_blocks`. Sweeping
`m` changes how many lanes pass it, with everything else held fixed — same
kernel, same 16 accumulators, same bias load, one block of four threads,
`n=4`, `k=2`:

| m | lanes passing the guard | result |
|---|---|---|
| 4 | 1 of 4 | writes nothing |
| 8 | 2 of 4 | writes nothing |
| 12 | 3 of 4 | writes nothing |
| **16** | **4 of 4 — uniform** | **correct** |
| **20** | **5 of 5 — uniform** | **correct** |

A kernel with no reconvergence is correct exactly when it never needed any.

### How it was localised, since two instruments lied first

The kernel was bisected with volatile marker stores at four points: entry, top
of `micro_tile_body`, inside the guard, and the epilogue. Entry and body-top
land; the guard marker does not. Dumping the guard's own inputs from inside the
kernel showed `m=4, n=4, row_blocks=1, col_blocks=1` — all correct. The guard
was right and the branch was still not taken, which is what pointed at
reconvergence rather than at arithmetic.

Two instruments had to be repaired first, and both would have produced a
confident wrong answer:

- **Non-volatile markers were dead-code eliminated.** A marker store to `C[2]`
  is provably overwritten by the epilogue, so the compiler removed it, and its
  absence read exactly like "control never got here".
- **The markers were inserted at the wrong occurrence.** `replace(..., 1)` on a
  line that appears in three kernels put two of them in `sgemm` and
  `sgemm_rb`. The disassembly then failed to find them in `sgemm_4x4` — which
  was true, and meant nothing. A third search used too small an address range
  and missed a marker that was there.

### What was wrong in the previous entry

Kept because the corrections are the useful part:

- "**Silent wrong answer**" is right, and understated. It is not that this
  kernel stops storing; it is that this kernel stops being a SIMT kernel.
- "**The boundary is the accumulator count**" is a fair reading of the trigger
  and says nothing about the mechanism. Sixteen accumulators plus one more live
  64-bit value crosses some threshold in the divergence pass; four and eight do
  not.
- "**If this were ordinary register pressure the frame would grow and the
  census would name the spill; it does neither**" — correct, and now
  explained. The frame shrinks because the function stopped carrying
  reconvergence state, not because it needed less of it.

### Why this is not a `sgemm_4x4` problem

The trigger is a property of the function, not of the fusion. Any kernel that
crosses the same threshold loses reconvergence the same way, silently, with no
diagnostic from the toolchain, and will pass every test whose control flow
happens to be uniform. The kernel that has lost divergence handling is exactly
the one whose author did not think divergence was involved.

**Reported upstream.** The toolchain is `clang 20.1.8`,
`github.com/vortexgpgpu/llvm.git @ 4c836512`, and the defect was re-verified
against it on the current source — which has since gained a third template
parameter on `micro_tile_body`, and reproduces unchanged: `sgemm_4x4` 0/0 while
`sgemm_2d`, `sgemm_2d_i`, `sgemm_4x2`, `sgemm_rb` and `sgemm` all keep theirs.
The report asks three things: whether the divergence pass has a bailout that can
fail OPEN, whether `__forceinline__` into several `__global__` entry points is
relevant when only the largest instantiation loses its splits, and confirmation
that they reproduce.

`tests/repro/sgemm_4x4_splits/count_splits.sh` decodes `vx_split`/`vx_join` out
of a device ELF per kernel. Counting them is a build-time check that does not
depend on picking a shape that diverges, and a correctness gate cannot make
that promise.

### What it costs us

The fused bias is worth **5.9% of a transformer block at S=16 and 6.8% at
S=8** — the qkv projections apply their bias in six launches over 128 elements
each, and a launch costs 2776 cycles before touching an element. Those figures
are quoted from the measurement that produced them and have not been re-taken
since; the fusion still cannot ship, so there is still nothing to measure.

It cannot ship on a workaround either. Any source form that happens to restore
the splits does so by falling under a threshold nobody has characterised, and
would be shipping on luck — a later compiler change moves the threshold and the
kernel goes quiet again, in a way no correctness gate catches. The fix belongs
in the divergence pass, which should fail closed and loudly rather than emit a
kernel with no reconvergence.

### 7.28 The NPU memory path is closed for allocation and copy — **OURS, CLOSED**

Found by trying to wire the GRX930 team's register model in, which is the first
thing that ever asked what an NPU device would do after it was enumerated.

`grxMalloc` → `allocate_device` → `vx_buffer_create(d->handle, …)`, and
`probe_npu_device` sets `d.handle = nullptr` because an NPU has no Vortex
handle. There is no `DeviceType::NPU` branch anywhere in `src/runtime/memory.cpp`
— not in `allocate_device`, not in `allocate_device_physical`, not in the
memcpy path. Measured directly against the installed driver:

```
vx_buffer_create(NULL, 64) -> 3     (VX_ERR_INVALID_VALUE)
```

So an allocation on an NPU device does not crash. It returns
`grxErrorInvalidValue` — *invalid value* — which blames the caller's size
argument for a device that simply has no allocator. That is the same class of
mistake this project already fixed once on the module-load path, where a
device with no pipeline was refusing with `grxErrorInvalidImage` and blaming
the binary.

The consequence is the one that matters: **`tests/libs/test_grxblas_npu.cpp`
could never have passed, hardware or not.** Its first act inside
`run_int8_case` is `grxMalloc`. Every one of its twenty-odd cases would fail at
the allocation, before reaching a single register. That test has been compiled
into every NPU build since it was written and has never executed a GEMM — it
skips at `no NPU device found`, which reads like an absent-hardware skip and is
actually hiding a missing subsystem behind it.

Two more, found in the same pass and blocking the same thing:

- **There is no seam to attach a register model to the *enumerated* device.**
  `probe_npu_device` news its own `npu_c930_device_t` and calls
  `npu_c930_detect` on it; `grxblas.cpp` has a *separate* file-static
  `g_npu_dev` and calls `npu_c930_detect` on that. Two handles, two detections,
  no injection point — so `npu_c930_attach_model`, which exists precisely so a
  model can stand in for hardware, cannot reach either of the devices the
  runtime actually uses. The four models in `test_npu_c930_model.cc` and the
  fifth in `test_npu_c930_shim.cc` all drive the backend directly, below the
  runtime, for this reason.
- **`populate_npu_properties` hardcodes `p.backend = GRX_BACKEND_SILICON`** and
  the name `"GRX930 NPU (silicon)"`, with the comment *"NPU is always real
  hardware"*. It is a claim about what the device is, made by a function with
  no way to know, in a codebase that has `GRX_BACKEND_SIMX` and
  `GRX_BACKEND_RTLSIM` for exactly this distinction. Today nothing can attach a
  model to the enumerated device, so the claim happens to hold; the moment the
  seam above exists, the same line reports a software GEMM model as silicon.
  The seam and this field have to land together — adding the first without the
  second builds the fabrication, and per `AGENTS.md` the backend field must be
  *derived* from how the device was reached, not asserted.

None of this is a GRX930 problem and none of it is fixed by their shim. The
shim makes the register half reachable (see `third_party/grx930/README.md`);
the memory half does not exist yet on our side.

**Two of the three are now closed.**

The seam is `src/backends/npu_c930/npu_c930_testing.h`:
`grxcp_npu_attach_model_for_testing()` installs a register model that
`probe_npu_device` detects through, and refuses after enumeration has run --
because a model installed late would flip the property below without changing
the device it describes, which is the fabrication the property exists to
prevent. `grxblas.cpp`'s file-static `npu_c930_device_t` is gone; it asks
`grxcp::npu_device_for(index)` for the handle the device table owns, so the
GEMM now runs on the device `decide_gemm_engine` made its decision about rather
than on a second one detected behind its back.

The backend field is derived. `GRX_BACKEND_MODEL` is appended to `grxBackend_t`
-- a software register model is neither `SIMX` (the Vortex functional
simulator) nor `RTLSIM` (which executes the RTL) nor `SILICON`, because it
executes nothing of the device at all -- and `populate_npu_properties` reads
the same variable `probe_npu_device` detected through. The device also names
itself: `"GRX930 NPU (software register model, NOT hardware)"`, where `grx-smi`
prints it. Watched failing: restoring the old unconditional
`p.backend = GRX_BACKEND_SILICON` turns three checks in
`tests/unit/test_npu_enumerated_model.cpp` red, with the device reporting
backend 5 and the name "(silicon)" while running on a C register file.

That test is also the first thing in this project to reach an NPU device
through the public API. It measures the remaining hole rather than asserting
it, and the reading is the one predicted above:

```
note  grxMalloc(256) -> grxErrorInvalidValue (invalid argument)
      totalGlobalMem is 65536 bytes and nothing allocates from it.
```

**The allocator is done too.** `allocate_device` gets a `DeviceType::NPU`
branch that carves the SoC's fixed 64 KB window with the same best-fit free
list every other device uses -- the window is registered as a slab with a null
`vx_buffer_h`, so `grxFree`, the interval map, `lookup_device_pointer` and the
sanitizer all work on it unchanged. There is no direct tier: that tier exists
so a large allocation can get its own driver buffer, and there is no driver
here, so a request the window cannot satisfy is out of memory rather than a
reason to ask for a second window.

**The first aligned block is reserved and never handed out.** A device pointer
on the NPU *is* the DDR byte offset -- no MMU, and `A_BASE` takes it literally
-- so an allocation at offset 0 would be indistinguishable from `grxMalloc`
failing, because null is already the failure signal. The GRX930 team hit the
same wall from the other side and fixed it with an out-of-band sentinel
(`NPU_DDR_ALLOC_FAILED`); we cannot, because the return type is `void*`, so the
fix is structural. It costs one alignment unit of 65536 and removes the
ambiguity rather than moving it somewhere a caller has to remember. Watched
failing: setting `kNpuReservedBase = 0` puts the first allocation at offset 0
and the null check goes red.

A device reset frees the window rather than taking it away —
`release_all_allocations` re-inserts it whole, because "every allocation on
this device is gone" means something different for a fixed window than for a
driver buffer. `grxMallocPhysical` uses the same window (there is one address
space and `VX_MEM_PHYS` has no meaning without an MMU); `grxMallocHost` is
refused by name, since pinning is a driver mapping and there is no driver. In
the CUDA surface, that is `cudaMallocHost`.

Measured through the seam: first allocation at offset 256, three live
allocations non-overlapping and 4-byte aligned inside the window, a request for
twice `totalGlobalMem` refused as `grxErrorMemoryAllocation` rather than
`grxErrorInvalidValue`, a freed extent reused at the same offset, and after
freeing everything a single allocation of nearly the whole window fits — which
is only true if the extents coalesced.

**`grxMemcpy` closes it.** The register hooks covered the control path and said
nothing about the data path, which had the same problem for the same reason. So
`npu_c930.h` grows a matching pair — `npu_c930_mem_read_fn` /
`npu_c930_mem_write_fn`, attached with `npu_c930_attach_memory` — and
`enqueue_copy` gets an NPU branch that copies synchronously through them,
before it reaches `resolve_stream` (there is no queue) or the three
`vx_enqueue_*` calls (there are no buffer handles; an NPU allocation's address
*is* its DDR offset). Device-to-device goes through a bounce buffer rather than
hook-to-hook, because the two extents may overlap.

**A device with no memory hooks is refused**, and that is every device today
except one with a model attached: the hardware path would be an mmap of the DDR
aperture or a bounce through the AXI DMA, and neither is written. Refusing is
the only honest answer — an accepted `memcpy` that moves no bytes leaves the
caller reading whatever was in the buffer.

With that, `tests/libs/test_grxblas_npu.cpp` executes for the first time. It
found two bugs in the NPU path (7.32) and two in itself (7.33) in the first
minute, which is the return on making an unreachable path reachable.

The allocator and copy path are closed. The free-memory figure and the fill
path are not; see 7.46 and 7.47.

### 7.29 Truncating a host pointer into a 32-bit base register fails silently, and not always out of range — **OURS, sharp edge**

`grxblasGemmEx` refuses any A/B/C above `0xFFFFFFFF` before casting, because the
NPU's `A_BASE`/`B_BASE`/`C_BASE` are 32-bit MMIO words. That refusal is right,
and on a 64-bit host it refuses *every* real allocation — which is worth stating
plainly, because it means the NPU GEMM path is unreachable from the public API
on any host we have.

The sharp edge is what happens when something below that guard truncates
anyway. A truncated pointer is not reliably an out-of-range address; it is an
**arbitrary** one. Measured, same machine, same program:

| allocator | pointer | low 32 bits | inside the c930's 64 KB DDR window? |
|---|---|---|---|
| glibc `malloc` | `0x55ef9bfc62a0` | `0x9bfc62a0` | no |
| ASAN `malloc` | `0x506000000020` | `0x00000020` | **yes — offset 32** |

An address decoder can refuse the first. It cannot refuse the second: 32 is a
perfectly ordinary DDR offset, so the DMA is aimed at a valid-looking location
that has nothing to do with the buffer, and the corruption is silent.

This was found the hard way. `test_npu_c930_shim.cc` originally truncated a live
`malloc()` and asserted the result was refused. It passed — under glibc, by
luck. Rebuilt under ASAN during a sabotage run, the same check went red because
the allocator returned a pointer whose low word landed *inside* the window. A
gate whose verdict depends on allocator internals is not a gate; both addresses
are now pinned as constants and both outcomes are asserted, the second one
precisely because it is the dangerous one.

### 7.30 An unrecognised backend printed as `silicon` — **OURS, fixed**

`grx-smi --json` rendered `grxDeviceProp_t.backend` with a chained ternary whose
last arm was `: "silicon"`. Every value that was not one of the five named
before it — including every value outside the enum — printed as silicon. The
field exists so a caller can tell a simulator from a chip, and the fallthrough
answered "chip" for anything it did not recognise.

`grxcp::backend_name` in `context.cpp` had this right the whole time: it is a
switch with a `return "unknown"` after it. There were two copies of one mapping
and only one of them was honest, which is how the other stayed wrong.

Found by measurement, not by reading, and by an outside proposal. The GRX930
team offered three constants for this field so that an attached software
register model would stop being reported as silicon —
`NPU_DPI_BACKEND_EMULATION` 0x10, `SIMULATION` 0x11, `SILICON` 0x00. Assigned
to `p.backend` against the code as it stood, all three made it worse:

| `p.backend = ...` | `grx-smi --json` said | `backend_has_vm` |
|---|---|---|
| `NPU_DPI_BACKEND_EMULATION` (0x10) | `"silicon"` | no |
| `NPU_DPI_BACKEND_SIMULATION` (0x11) | `"silicon"` | no |
| `NPU_DPI_BACKEND_SILICON` (0x00) | `"simx"` | **yes** |

The first two are the fabrication the constants were meant to prevent. The third
collides with `GRX_BACKEND_SIMX == 0` and switches on `backend_has_vm`, which
would advertise managed memory on a device with no MMU — re-opening 7.5.

The JSON arm is a switch with a `return "unknown"` now. The value collision is
not fixable from here and is not ours to fix: **a foreign header must not
assign values for another project's typed field.** What GRX930 can usefully
publish is the distinction — software model / RTL-backed / silicon — and the
mapping into `grxBackend_t` belongs in our code, next to the seam that attaches
the model. That mapping needs one new enum value (a software register model is
neither `SIMX` nor `RTLSIM` nor `SILICON`); their `SIMULATION` maps onto the
existing `GRX_BACKEND_RTLSIM`, and their `SILICON` onto `GRX_BACKEND_SILICON`.
Appending a value is ABI-safe; reusing an existing one would not be.

### 7.31 A guard that wraps is not a guard — the same shape, three times in one exchange — **CROSS-TEAM, pattern**

Recorded as a pattern rather than a defect, because it turned up three times in
four days in three different pieces of code, written by two teams, and each time
it took a run to see.

1. **7.29, ours.** `grxblasGemmEx` casts a device pointer into a 32-bit
   `A_BASE`/`B_BASE`/`C_BASE`. A truncated 64-bit pointer is not an out-of-range
   address, it is an *arbitrary* one: glibc gave `0x9bfc62a0` (outside a 64 KB
   window), ASAN gave `0x00000020` (offset 32, inside it, indistinguishable from
   a real allocation).
2. **The shim's extent check.** `a_end = A_BASE + m*k` compared against
   `NPU_DDR_SIZE`, in `uint32_t`. With `A_BASE = 0xFFFFFFF0` the sum wraps to
   `0x10` and the check passes. Watched: a byte write at `0xFFFFFFFF` landed on
   `ddr[0..2]` with no error raised; the GEMM path segfaulted under ASAN.
3. **The GRX930 allocator's fit test.** `if (padding + size > block->total)
   continue;` — `padding + size` in `uint32_t`. Measured against their
   `1c279ab`: after one small allocation leaves a free block at offset 10,
   `npu_ddr_alloc(&a, 0xFFFFFFFF, 4)` computes `2 + 0xFFFFFFFF = 1`, sails past
   the test, and **returns offset 12 for a four-gigabyte allocation out of a
   64 KB window.** Their `e02f460` refuses it.

Same shape every time: **a bounds check computed in the same width as the value
it is bounding.** `base + extent <= LIMIT` and `extent <= LIMIT - base` are the
same statement in arithmetic and different programs in C, and the first one is
the one everybody writes.

The rule this project takes from it: a bounds check is either done in a wider
type than the address, or written so no addition or subtraction can leave the
representable range — `base < LIMIT && extent <= LIMIT - base`. Our adapter's
`in_window()` does it in 64-bit and keeps doing it even now that the shim checks
too. Two guards for one hazard is not redundancy when they live in different
processes: the one that matters is the one inside the address space being
protected.

The corollary is about testing, not arithmetic. All three were found by running
a value near the edge of the type, and none by reading. A guard that has never
been shown a wrapping input has not been tested; it has been reviewed.

### 7.32 The NPU GEMM was column-major on one side and row-major on the other — **OURS, silent wrong answer, fixed**

Found in the first minute the NPU path ever ran.

`grxblas.h` opens with *"Shaped after cuBLAS, including its column-major
convention."* The c930 reads `A[i*K + p]` and `B[p*N + j]` and writes
`C[i*N + j]` — row-major, with the natural strides. `npu_gemm_path` checked
`lda == m && ldb == k && ldc == m`, which is the column-major contiguous case
and is right, and then passed the three pointers to the engine unchanged. Its
comment told the caller to "ensure the buffers are contiguous and row-major",
which a caller cannot do: the buffers came from a column-major API.

So the NPU path computed the right answer when `m == k == n` and a wrong one,
silently, otherwise. It had never been observed because it had never executed
(7.28).

**The fix costs nothing.** A column-major matrix read row-major *is* its
transpose, so

```
C(col-major, m x n) = A(m x k) . B(k x n)
```

is the same bytes as

```
C^T(row-major, n x m) = B^T(n x k) . A^T(k x m)
```

which is what the engine computes if it is handed B where it expects A, A where
it expects B, and the dimensions swapped. No copy, no transpose pass, no
staging buffer.

**The consequence has to be stated, because it is surprising.** The engine's
bounds now apply to the caller's dimensions *crossed*: the caller's `n` must
fit `MAX_M` (8) and the caller's `m` must fit `MAX_N` (12). The refusal message
says so by name rather than reporting a bare limit. `tests/libs/
test_grxblas_npu.cpp` had `MAX_M x MAX_N x MAX_K` as its "maximum dimensions"
case, which was written against the un-swapped path and is exactly backwards;
the largest legal shape is `m=MAX_N, n=MAX_M, k=MAX_K`.

Watched failing: removing the swap turns **15 of 16 numerical cases red**,
including the square ones, because the reference is column-major now too.

### 7.33 A test that had never run was also wrong — **OURS, fixed**

Two defects in `tests/libs/test_grxblas_npu.cpp` itself, both found by running
it for the first time, and both invisible for as long as it exited 77 before
reaching them. Recorded because the lesson is about the shape of the risk
rather than about either bug: **a test that compiles and never executes is
worse than a test that does not exist, because it looks like coverage.** This
one had a section list, deterministic fills, an exact-integer comparison and
twenty cases, and not one of them had ever been evaluated.

1. **It punned integers through a `float*`.** Every call passed
   `reinterpret_cast<const float*>(&alpha)` with `alpha` an `int32_t` — the
   cuBLAS convention, where the scalar's type follows `computeType`. Ours is
   not that API; `grxblas.h` says alpha and beta are floats in both cases and
   must hold exactly representable integers. So the library was handed the bit
   pattern of an integer and asked to read a float: `alpha = 1` arrives as
   1.4e-45, and the refusal path printed `alpha=0.0 beta=0.0` for a case that
   meant 0 and 1. Every GEMM would have been refused for a non-unit alpha it
   never had.
2. **Its reference used a layout that does not exist.** It indexed row-major,
   `A[i*lda + l]`, with `lda = m` — but row-major `A[m x k]` has row stride
   `k`. The two agree only when `m == k`, so the square cases would have passed
   and every other shape disagreed with the engine for a reason that had
   nothing to do with the engine. First run after the seam landed: `N=1` wrong
   in all four elements, `K=1` wrong in twelve of sixteen. Now column-major
   throughout, matching the API it is testing.

### 7.34 The shim's performance counters are not the RTL's — **CROSS-TEAM, do not quote them**

The GRX930 team's software shim is register-model-accurate and we have said so
repeatedly. Its **counters** are a different claim, and now that the same shapes
have been run against the RTL under Verilator, the two can be compared. At the
engine's M=4 N=4 K=8 INT8:

| register | shim | c930 RTL | |
|---|---|---|---|
| `CYCLE_LO` `0x24` | 22 | **224** | 10.2x |
| `OP_COUNT` `0x2c` | 256 | **1280** | 5x |
| `STALL_CT` `0x30` | 0 | **64** | the shim declares no stalls |
| `DMA_CT` `0x34` | 22 | **320** | 14.5x |

Three of the four disagree by an order of magnitude, and they do not merely
disagree in scale — they count different things. `OP_COUNT` in the shim is
`M*N*K*2`, a property of the problem; the RTL's rises with the tiling, not with
the element count (1x1x1 gives 160, 4x4x4 gives 640, 8x8x8 gives 5120). And the
RTL's `DMA_CT` **exceeds its own `CYCLE_LO`** on every shape measured (320 vs
224; 3077 vs 2592), which means the two counters do not share a time base.

The shim's own header is careful — "NOT cycle-accurate" — so this is not a
defect in it. It is a boundary worth naming, because the numbers are readable
through the same register at the same address and nothing at the call site says
which kind of device answered. **A cycle count read from a model is a model of
a model.** `grxDeviceProp_t.backend` is the discriminator, and it is derived
rather than asserted precisely so a caller can tell.

Nothing in grxcp reads these counters today. The rule this records is for when
something does: a performance number is only reportable alongside the backend it
came from, and `GRX_BACKEND_MODEL` numbers are not the device's.

**Both counters were then explained by the GRX930 team, and the explanations
were checked against the RTL rather than accepted. One held; one did not.**

`DMA_CT >= CYCLE_COUNT` is expected and correct. They are on different time
bases: `DMA_CT` starts at `CTRL.START` and spans the whole DMA phase (A/B load,
core compute, C writeback), while `CYCLE_COUNT` starts later, when the core
receives `i_start` from the DMA. True on all twenty shapes measured. Nothing to
do.

`OP_COUNT` was given as

```
OP_COUNT = ceil(M/NUM_ROWS) * ceil(N/NUM_COLS) * ceil(K/NUM_ROWS) * NUM_ROWS * NUM_COLS
```

— hardware PE firings, `NUM_ROWS x NUM_COLS` per `S_RUN` cycle. **It misses all
twenty shapes**, low by 10x to 40x. The measured relation is

```
OP_COUNT = 10 * M * ceil(N/NUM_COLS) * ceil(K/NUM_ROWS) * NUM_ROWS * NUM_COLS
```

which reproduces every one of the twenty exactly. Two differences: a factor of
10 (the `S_RUN` phase runs ten cycles per pass, not one), and **`M` is not
tiled** — it enters linearly where their formula has `ceil(M/NUM_ROWS)`. That is
the physically sensible shape for a systolic array: `N` and `K` are what the
array's dimensions tile, while `M` rows stream through it.

The method is worth recording as much as the result. A first fit over the
original twelve shapes gave `... * 10 * min(M, NUM_ROWS)`, which also matched
all twelve. It was **not** reported, because a fit to the points it was fitted
to is not evidence. Eight new shapes were chosen to break it -- `M = 3, 5, 6, 7`
straddle the tile boundary where `min()` and linear `M` diverge -- predicted in
advance, and then run:

| shape | first fit predicted | RTL measured |
|---|---|---|
| M=3 N=4 K=4 | 480 | 480 |
| M=5 N=4 K=4 | 1280 | **800** |
| M=6 N=4 K=4 | 1280 | **960** |
| M=7 N=8 K=4 | 2560 | **2240** |
| M=8 N=12 K=5 | 7680 | 7680 |

Three misses, all at a partial second tile, all in the direction that says `M`
is linear. The corrected form was then checked against all twenty and misses
none. **It is still a fit, not a reading of the RTL**, and it is reported to the
team that owns the design as a fit — the same standard we held them to when
their `CYCLE_COUNT` explanation turned out to be right and our guess about it
was wrong (7.28).

#### The fit stopped being a fit: the constant was `NUM_ROWS + NUM_COLS + 2`

The array then widened to 8×8 (`06d82fd`, confirmed as the shipped default in
`9f3c2b3`), which invalidated all twenty measurements — we said so at the time
and owed a re-derivation. Re-derived now, in `tests/repro/npu_opcount/`, and it
came back as something better than a refit.

GRX930's new timing note gives the `S_RUN` pass length as `NUM_ROWS + NUM_COLS
+ 2`. **That is exactly 10 at 4×4** — our unexplained constant. So the
prediction, written into the harness before it was run: at 8×8 the constant must
be **18**, against a rival hypothesis that it is literally 10 and their
published form which drops `M` entirely (`MAX_M=8` makes `ceil(M/8)` always 1).

| | 8×8 | 4×4 | total |
|---|---|---|---|
| `(R+C+2)·M·ceil(N/C)·ceil(K/R)·R·C` | **15/15** | 15/15 | **30/30** |
| constant literally 10 | 0/15 | 15/15 (same formula here) | — |
| their published `ceil(M/R)·ceil(N'/C)·ceil(K/R)·R·C` | 0/15 | 0/15 | **0/30** |

So `OP_COUNT` is now **parameterized rather than fitted**, and holds at two
array widths — which one width could not have established. The 4×4 rebuild also
reproduces the historical spot values on the current RTL without adjustment:
`1×1×1 → 160`, `4×4×4 → 640`, `M=4 N=4 K=8 → OP_COUNT 1280, CYCLE_LO 224`, and
the `2592` from the `DMA_CT` note above.

**Their cycle model is exactly right — 30/30 across both widths**, from 12
cycles to 2592:

```
CYCLE = M × [ (K+1)·N + ceil(K/R)·(R+C+2)·ceil(N/C) ]
```

That changes how the disagreement should be read, and it is worth being precise
about: their model of the engine is not wrong, it is right to the cycle. **The
two formulas in their own document are inconsistent with each other**, and the
cycle one is the correct one. Dividing our `OP_COUNT` by `R·C` gives back the
`S_RUN` term of their cycle formula exactly, so

> **`OP_COUNT` is the array's area times the cycles it spends in `S_RUN`** —
> every PE counted on every `S_RUN` cycle, fill and drain included.

It is therefore **not a count of useful MACs and must not be reported as one**:
at 8×8 a `K = NUM_ROWS` pass carries `(R+C+2)/R = 2.25×` of fill/drain inside
the number. Anything in grxcp that ever surfaces this counter has to say what it
counts, or it will be read as throughput.

One defect in our own harness, caught by the calibration and worth recording
because of what it is: the first poll was `while (status & BUSY)` with no wait
for `BUSY` to *rise*, so it exited on its first read and the first command after
reset reported `OP_COUNT = 0` and wrong answers. **That is the same defect, in
the same shape, as the rtlsim `run()` bug we reported to grxgpu** — sampling a
level signal before its transient. We have now made it ourselves twice.

### 7.35 `grxblasGemmEx` runs on the c930 RTL — **OURS, done; still not silicon**

`tests/rtl/test_npu_rtl.cpp`, built only with `-DGRXCP_C930_RTL_DIR=<path>`.
The whole stack in one test: `grxMalloc` carves the DDR window, `grxMemcpy`
moves A and B into it, `grxblasGemmEx` routes to the NPU engine and programs the
CSRs, the Verilated RTL runs the GEMM through its own AXI master, and
`grxMemcpy` reads C back. Ten shapes, all matching a column-major host
reference.

**No DPI, no CPU, no firmware.** Every port of `c930_npu_top` is top-level, so
Verilator hands them to C++ as plain members: the harness drives the AXI4-Lite
slave for CSRs and services the AXI4 master against a C++ DDR array. That
sidesteps the GRX930 tree's `verilate-npu` target (whose DPI bridge is not
connected in either direction) and `verilate-grxcp` (which stops on three
Verilator errors in the rv64imac core), neither of which we need.

Two things it settles that no model could:

- **The transposed operands are right on the design, not just on our
  arithmetic.** 7.32's swap was derived from the layout conventions; the RTL
  agrees with a column-major host reference on every legal shape.
- **The crossed bounds are the RTL's, not ours.** The caller's `n = 9` makes the
  engine's `M = 9`, and the library refuses it; the caller's `m = 12, n = 8` is
  accepted and computes correctly. The wall is where 7.32 said it was.

It also confirms, from the RTL rather than from a header, that `0x28` reads 0 —
`ADDR_CYCLE_HI` is declared and never decoded.

**The parameters are passed explicitly and this matters.** `c930_npu_top`
declares `NUM_ROWS=8, NUM_COLS=8, MAX_M=64, MAX_K=256, MAX_N=8` — the "core
defaults" of 7.26. `c930_soc_top` instantiates `4/4/8/16/12`. Verilating with
the defaults builds a different machine than the one `NPU_C930_MAX_*` describes,
which is 7.26 in live form; the build passes `-GNUM_ROWS=4 -GNUM_COLS=4
-GMAX_M=8 -GMAX_K=16 -GMAX_N=12`.

**A simulation is not silicon.** The device reports `GRX_BACKEND_RTLSIM` and
names itself "RTL through Verilator, NOT hardware"; the seam refuses to let
anything attached through it claim `GRX_BACKEND_SILICON` at all. Executing the
design is a real step past executing a model of its interface, and it is not
timing closure, a physical DDR, a clock domain crossing, or a part in a socket.
The phase 7 exit gate is unchanged.

### 7.36 `rtlsim` was never blocked — it was unbuilt, in the other checkout — **OURS, gates closed**

The roadmap said `rtlsim` "cannot be run from this checkout", because the
grxgpu working copy in the build container has exactly two files under `hw/`.
That was accurate about the container and wrong about the platform: the GRXGPU
tree on the development machine carries 404 RTL files, `hw/dpi/dpi_util.cpp`,
`sim/rtlsim/` and `sw/runtime/rtlsim/` — 3.9 MB, sitting there the whole time.
Staged across and built with the system Verilator 5.020, `librtlsim.so` and
`libvortex-rtlsim.so` link on the first clean attempt.

**A claim about a checkout had been standing in for a claim about the
platform.** Nobody had looked in the other tree, and the sentence was true
enough to survive being read. It cost four exit-gate clauses.

Two are now closed. The same binaries, `VORTEX_DRIVER=rtlsim` and nothing else
changed:

| gate | result |
|---|---|
| phase 0 — `grx-smi` on real `rtlsim` | correct, non-fabricated properties from a Verilated GRX-G100 |
| phase 1 — `vecadd` on `simx` **and** `rtlsim` | 64/64 elements correct on both |
| phase 1 — `sgemm` | `test_grxblas` 0 failures on `rtlsim`, batched cases and argument validation included |

### And the honesty machinery is visibly doing its job

This is the first time two *genuinely different* GRX-G100s have been put in
front of the same `populate_properties`, and the capability lists differ
correctly:

```
simx     capabilities   launch streams events memcpy gemm tensor async-copy cooperative
rtlsim   capabilities   launch streams events memcpy cooperative
```

Because this RTL is built with `VX_CFG_EXT_TCU_ENABLED=0` and
`VX_CFG_EXT_DXA_ENABLED=0`, and the runtime derives those bits rather than
asserting them. Confirmed at the source rather than inferred from the printout —
`VX_CAPS_ISA_FLAGS` reads `0x63380901128` on simx (TCU and DXA set) and
`0x3380901128` on rtlsim (both clear). Warp geometry differs too: 16 warps per
SM on simx, 4 on rtlsim.

A device that had claimed a tensor unit its RTL does not contain would have been
the phase 0 gate failing while printing green, and it did not.

### The near-miss, because it is the same shape as everything else this week

The first `grx-smi` run against `rtlsim` printed `tensor async-copy` and 4 warps
per SM. That reading was **the mock**: the binary came from
`build-mock/cmake-npu`, built with `-DGRXCP_USE_MOCK_DRIVER=ON`, so it never
opened either driver. `detect_backend()` reads `$VORTEX_DRIVER`, so the header
still said "(rtlsim)" — the one field that does not need a device to answer.

It was caught by asking the driver directly for `VX_CAPS_ISA_FLAGS` and finding
TCU clear on the backend that had just claimed a tensor unit. **A mock answers
every question you ask it, including questions about a backend it has never
heard of**, and the name of the backend is exactly the field that stays
plausible. Anything claiming to measure a backend has to be built against that
backend's driver; `build-real` exists for this and was not used first.

### What this does not close

This `rtlsim` configuration is **not the same machine as `simx`** — no TCU, no
DXA, 4 warps per SM instead of 16. So:

- Phase 3's tensor gate cannot run here at all: `grxblasGemmEx`'s fp16 path
  needs a TCU this build does not have, and the honest device correctly refuses
  it rather than pretending.
- Nothing here says anything about silicon. `rtlsim` executes the RTL, which is
  a real step past `simx` executing a functional model of it, and it is still a
  simulation.

### Phase 2 is fully met on `rtlsim`, and phase 4 is not

Run after the driver existed, same binaries, `VORTEX_DRIVER=rtlsim`:

| phase 2 clause | result |
|---|---|
| a warp reduction using `__shfl_down_sync` | `sample_04_warp_shuffle_reduce` PASSED |
| `grx-sanitize` detects a planted out-of-bounds write and reports the source line | 1 finding: `oob-global write of 4 bytes at tests/kernels/sanitize/kernel.cpp:31:29 in san_oob_write`, with the address, the nearest live allocation, and the thread |
| `grx-prof` produces a Perfetto trace a human can read | 9 events — `h2d`, `d2h`, `fill`, `device cycles` |

`grx-prof`'s own banner is backend-aware and says the right thing without being
told: *"On rtlsim that measures the simulator, not the device. Compare kernels
by cycles, not by milliseconds."*

**Phase 4's `.grx.cpp` clause holds; its CUDA-samples clause does not, and the
reason is worth keeping.** `grxcc_vecadd` — a single-source `.grx.cpp` compiled
by `grxcc` — passes on `rtlsim`. But `sample_01_vector_add` and
`sample_03_reduction_shared` are refused:

```
launch exceeds a per-core resource bound
```

Not a defect. `01_vector_add.cu` line 48 reads `const int threadsPerBlock = 32`,
and this configuration's `maxThreadsPerBlock` is **16** — 4 lanes x 4 warps,
against `simx`'s 4 x 16 = 64. The device refuses a launch it cannot hold, by
name, instead of running a truncated grid.

That is the portability lesson underneath phase 4's clause and it is the same
one CUDA code carries everywhere: **a block size written as a constant is a
constant about one machine.** The samples are unmodified CUDA, which is the
point of the clause, and unmodified CUDA picks 32 or 256 without asking. The
clause is met on `simx` and cannot be met on this `rtlsim` config by any
amount of work on our side — the honest options are to run `rtlsim` at a
config with more resident warps, or to record the clause as configuration
dependent, which is what this entry does.
- Nothing here says anything about silicon. `rtlsim` executes the RTL, which is
  a real step past `simx` executing a functional model of it, and it is still a
  simulation. Every timing claim in this project already carries its backend for
  this reason.

### 7.37 With more than one core, `rtlsim` delivers kernel arguments on every *other* launch — **CLOSED: `Processor::run()` samples `busy` before the post-start transient**

**Resolved.** It was never an argument path defect. `Processor::run()` in
grxgpu's `sim/rtlsim/processor.cpp` ends the frame on the wrong edge, so on
alternate launches the kernel executes for one cycle instead of ~2300 and
writes nothing — and is never made up later: with a distinct output buffer per
launch, 4 of 8 are written at read time and **4 of 8 at the end of the run**, so
no work is carried over. Nor is anything stale: the probe memsets before every
launch, so a launch that does not run reads zeros. The plain statement is that
half the launches do not execute at all,
which is what made it look like arguments arriving on every other launch.

The `busy` waveform is identical on every launch, including the first:

```
t=0 busy=1 | t=1 busy=0 | t=2 busy=1 | t=2318 busy=0
```

`busy` is already high on entry — out of reset, and again at the end of every
frame — and dips low for exactly one cycle after the start pulse before the new
frame asserts it. Against that, `run()`'s "wait for device to go busy" loop
never executes (busy is already high, measured `wait_i = 0`) and its drain loop
takes its first tick onto the dip and exits (measured `busy_ticks = 1`).

The fix is thirteen lines: wait out the dip before sampling, which restores the
intent the file already documents. Measured with the loop compiled in and
switchable, so the control is the same binary:

| | `test_grxblas`, rtlsim, 4 cores | `sgemm_shape` × 8 |
|---|---|---|
| without | args never arrive, then `VX_lsu_slice.sv:233` misaligned abort at `addr=0x100000001` | 4/8 |
| with | **PASSED (0 failures)** | **8/8** |

**Closed upstream.** grxgpu carried it as `3d8785f11`, whose
`sim/rtlsim/processor.cpp` is byte-identical to what was measured here
(md5 `e3fd5b67…`); verified on that commit: probe 8/8 by both instruments,
`test_grxblas` PASSED at 4 cores. `5325b06a7` adds the drain-iteration
diagnostic so the placement can be checked from a build rather than read off a
diff.

**It took two rounds, and both of the wrong turns are worth keeping.**

*Their first fix put the drain BEFORE the start pulse* (`506e21321`), which is
where we tried it first too. Measured on their commit verbatim: probe **7/8**,
`test_grxblas` still aborting on the same misaligned dereference. The dip is one
cycle *after* the pulse, so draining beforehand does not make the pulse land on
a low `busy`. Only launch 0 fails — at reset the pre-drain runs 1 tick against
roughly 1650 on every later launch — and launch 0 is the launch `grxblas` uses
to read the kernel's tile geometry, so everything downstream falls over. Moving
the block seven lines down is the entire difference between 7/8-and-aborting and
8/8-and-passing.

*And we sent them a mechanism for that which was wrong.* We said the 7/8 was
results landing one launch late, invisible to a regression test reusing one
buffer. To remove the luck from having caught it at all we built
`parity_probe2.cpp` — a distinct output buffer per launch, checked right after
each sync and re-read at the end, which detects work arriving in a later call.
**It refuted our own story**: zero buffers filled late, every launch after the
first writing its own buffer in its own call. The hazard is narrower than we
claimed — the first launch, and only the first — and we had shipped an
explanation that fit the symptom as though it had been tested. Corrected with
them the same day.

Two things this closes out of the account below.
**The "wait for busy" hypothesis was never tested here** — the entry looked at
the argument path because that is where the symptom pointed, and the symptom
was two layers downstream of the cause. And the entry's suspicion of the
`std::async` asymmetry, recorded below as "present in the backend that works",
was **correct**: grxgpu's `b09ca185e` closes that race and does not change this
result. It was briefly recorded as too strong an elimination when that commit
arrived, and that retraction was the actual error — a measurement was discarded
because someone with more context asserted otherwise. The measurement was right.

What follows is the investigation as it stood before the mechanism was found.
It is kept because the eliminations in it are still valid and because the
misdirection is instructive: every candidate below is downstream of a
simulation-shim handshake that nothing in the list even names.

---

This entry was first written with the confound unresolved and a misaligned
pointer as its headline. Both have moved. The confound is isolated, the
misalignment turned out to be a symptom of something larger, and the pattern
that was described here as "scattered" was not scattered at all. What follows
is the corrected account; the method that corrected it is the part worth
keeping.

**The variable is core count, and the missing cell now exists.**

| backend | cores | TCU | warps | `test_grxblas` | args delivered |
|---|---|---|---|---|---|
| `rtlsim` A | 1 | off | 4 | passes | 8/8 |
| `rtlsim` C | 1 | on | 16 | passes | 8/8 |
| **`rtlsim`** | **2** | on | 16 | **RTL assertion** | **4/8** |
| **`rtlsim`** B | **4** | on | 16 | **RTL assertion** | **4/8** |
| `simx` | 1 | on | 16 | passes | 8/8 |
| **`simx`** | **4** | on | 16 | **passes** | **8/8** |

The last row is what turns this from a thing we saw into a bounded defect, and
the two-core row is what kills the obvious theory.

Build C is the run this entry previously asked for and did not have. It holds
TCU and warp count at build B's values and changes only `NUM_CORES`. Both gates
pass on it. TCU and warp count are exonerated; one variable is left.

### What is actually wrong

Not alignment. `sgemm_shape`, launched eight times with the same argument blob,
the same output buffer and the same argument size — nothing varying but the
launch index:

```
1 core:   wrote wrote wrote wrote wrote wrote wrote wrote      8/8
4 cores:  ----- wrote ----- wrote ----- wrote ----- wrote      4/8
```

Strict alternation, deterministic across processes, and **the first launch is
one of the failures** — so this is not a stale value left by a predecessor.
A silent launch takes the kernel's own early return: `sgemm_shape` begins with
`if (arg->abi_version != GRXBLAS_SGEMM_ABI_VERSION) return;`, and the host
wrote 3 into that field. The kernel is not seeing the arguments the host
staged.

Three things were measured rather than assumed, and each removed a candidate:

- **`grxMalloc` is clean on the failing build.** The earlier version of this
  entry asserted the host "passes `sargs.out` from a `grxMalloc` that is at
  least 256-aligned". That was an assumption. Measured on build B itself,
  `grxMalloc(28)` returns `0x10000, 0x10100, 0x10200, 0x10300` — 256-aligned,
  identical to SimX. The allocator was never the suspect it looked like.
- **Argument size is not the variable.** Sizes 16/24/32/48/64 appeared to
  alternate pass/fail, which reads as a size effect until the sizes are held
  fixed: at 16 bytes alone, both outcomes still occur, in the same alternating
  order. The first sweep was measuring launch index and calling it size.
- **A failing launch writes nowhere.** Eight launches with eight *distinct*
  output buffers leave buffers 0, 2, 4, 6 untouched and 1, 3, 5, 7 correct.
  No buffer is written twice and none is written by the wrong launch, so the
  kernel is not running with a neighbour's arguments — it is running with
  arguments whose `abi_version` field is not 3.

**Where the misaligned access came from.** `VX_lsu_slice.sv:233` fired on
`addr=0x100000001` at `PC=0x180001b80`, which disassembles to `sw a2,0(a0)`
with `a0` loaded by `ld a0,8(a0)` — that is `arg->out`, the pointer field at
offset 8. On that particular launch the `abi_version` word happened to read
back as 3 while `out` did not read back as `0x10000`, so the kernel passed its
own guard and dereferenced a value that was never written. The assertion is a
downstream consequence of the argument blob not arriving, not an independent
defect. It is still the most useful thing that happened, for the reason below.

### What is still open

The mechanism is below grxcp. `launch_common` hands `args_host` and
`args_size` straight to `vx_enqueue_launch`; everything between that call and
the kernel's first load belongs to the Vortex runtime and the RTL. This entry
does not name a cause, because nothing measured here distinguishes a staging
buffer written to one place and read from another, a cache line not made
visible to the core the CTA landed on, or a dispatch path that only publishes
arguments on alternate transactions. A period of 2 on a 4-core part is itself
unexplained and worth explaining.

Two of the three runs this entry asked for have been made, and both narrowed
it.

**`simx` at `NUM_CORES=4` delivers arguments on all 8 of 8 launches** and
passes both gates. The functional model at the same core count, warp count and
TCU configuration does not reproduce it. grxcp is byte-identical across the two
— `launch_common` hands the same blob to the same `vx_enqueue_launch` — so
grxcp is exonerated, and so is everything the two backends share, which
includes `sim/common/cmd_processor.cpp`, where the blob is staged by
`CMD_MEM_WRITE`, and `sw/runtime/common/utils.cpp`. What is left is
`sw/runtime/rtlsim/vortex.cpp`, the Verilated model, or the RTL.

Worth recording that the two drivers are structurally identical exactly where
it would have been easy to lay the blame: both run `processor_.run()` on a
`std::async` future, both let `dram_read`/`dram_write` reach `ram_` without
waiting on it, and both guard only `vortex_dcr_read` with `future_.wait()`.
That asymmetry looked like the answer for about ten minutes. It is present in
the backend that works.

**`NUM_CORES=2` behaves exactly like `NUM_CORES=4`** — the same 4/8, the same
alternation, the same phase. A period of 2 at two cores and a period of 2 at
four is not a round-robin over cores; that would give a period of 4 on the
four-core part. Whatever alternates has two states regardless of how many cores
exist, and it only exists once more than one does.

**The corruption is finer than a cache line.** In the run that asserts, the
kernel's `abi_version` load at offset 0 returns 3 correctly — it passes its own
guard — while `out` at offset 8 does not. Both fields sit inside the same
16-byte struct and the same 64-byte line, so a whole-line staleness story does
not survive it.

One attribution was checked rather than assumed. `PC=0x180001b80` was first
symbolized against `grxblas_kernels.elf`, but the module actually loaded is
`grxlibs_kernels.vxbin`. Disassembling the second binary puts the same
`sw a2,0(a0)` at the same address in `__vx_kentry_sgemm_shape`, so the reading
holds — but it held by luck, and the check cost one command.

What is still unmeasured, and would narrow it further:

1. Instrumenting the runtime's argument staging to print the device address it
   writes, and having a kernel report the address it reads.
2. Whether the L1 dcaches are implicated. This configuration runs
   `DCACHE_WRITEBACK=1` with `L2_ENABLED=0`, so there is no shared level below
   the per-core L1s. A build with the dcache disabled would say.
3. Whether a kernel with a larger argument blob shows the same period.
   `vecadd` passes, but its gate launches once, which is a coin flip on a
   pattern with period 2.

### The part that does not depend on the mechanism

Two lessons, and the second is ours.

**A functional model that tolerates a misaligned access hides every misaligned
access.** SimX emits no diagnostic for this access on any configuration. 7.6 is
the same class from the FPGA direction — unaligned transfers rounded up to 64
bytes with all strobes set, which is silent corruption rather than a stop.
Misalignment is invisible on SimX, corrupting on FPGA, and fatal on RTL, and
only the last one tells you. **The backend that complains loudest is the one
worth running first**, and it had never been run.

**And a silent fallback in our own code is what let it stay quiet.**
`read_sgemm_shape` treats an unwritten buffer as "this module does not report
its geometry" and drops to the reference kernel — deliberately, so that a
module predating `sgemm_shape` still works. That is the right behaviour for an
old module and the wrong behaviour for a broken device, and from the host the
two are indistinguishable: an ABI-version mismatch and an argument blob that
never arrived both leave the buffer exactly as `grxMemset` left it. On build B
the effect is that grxBLAS quietly stops using its blocked kernels on half the
processes that load it, computes correct answers by the reference path, and
says nothing. The correctness gate cannot see it because the fallback is
correct. **A fallback that cannot fail is a fallback that cannot report**, and
this one sits directly on top of the argument path that turned out to be
broken.

`read_sgemm_shape` now says so. It still falls back -- refusing to run would be
worse than running the reference, and a guessed tile geometry would be a wrong
answer rather than a slow one -- but it prints which module went quiet, names
both causes, and states that the blocked kernels are off. Watched in both
directions before being believed: with `sargs.abi_version` sabotaged to 999 on
SimX the message appears **and `test_grxblas` still reports `PASSED (0
failures)`**, which is the whole argument for the message existing; reverted,
it is silent again. The first attempt to watch it proved nothing -- the gate
ran against `build-real/test_grxblas`, which statically links grxblas and
predates the edit, so both the silence and the sabotage were measurements of a
stale binary. `strings` on the built library is what caught it.

### 7.38 The runtime is not safe to call from more than one host thread — **CROSS-TEAM + DOC, silent**

CUDA's runtime API is thread-safe. Ours has never said whether it is, and until
now the question was academic: the GRX930 host was a single RISC-V64 core, so
"one thread touches the driver" held by construction. It went to **four cores
with a directory-coherent shared L2**, and the question stopped being academic.

Measured rather than read — four threads, real calls, under ThreadSanitizer,
with TSan first watched firing on a deliberate race and every operation checked
against a **single-threaded control** that passes (`tests/repro/host_threads/`):

| stage | grxcp's own state | underneath |
|---|---|---|
| allocator, 160 ops | **0 races, 0 failures** | — |
| module load / unload | 0 races | **19 of 40 loads fail**: `address range overlaps with existing allocation` |
| events | 0 races; locks correctly | **5 data races**, all `libvortex` |
| launches, per-thread streams | 0 races | **7 data races**, `libvortex` and the simulator's DRAM model |

**No grxcp code owns a racing access.** Every `#0`/`#1` frame belongs to
`libvortex`; grxcp appears at depth 2+ as the caller, and once as the owner of a
mutex TSan noted it taking. That was verified rather than assumed — grxcp links
into the test binary, so its frames appear as `stress+0x…` and are easy to
mistake for the backend's.

The sharp one is an event-lifetime defect in the Vortex runtime:
`vx_event_release` calls `pthread_cond_destroy` on a condvar while another
thread is inside `pthread_cond_broadcast` on it, reached by an ordinary
sequence — create an event on one thread, let another thread's queue signal it,
destroy it. `vx::Event::signal`, `::complete`, `::wait_value` and
`vx::Queue::worker_loop` all appear in the same run, so it is the object's whole
lifetime rather than one call. The module failure is a different shape: nothing
races on a word, so TSan is silent, but `vx_module_load_bytes`'s check-and-
reserve of the image address range is not atomic and concurrent loads of the
same `.vxbin` collide where sequential loads of it do not.

**Two things follow, and they are separable.** The runtime defects belong to
grxgpu and are reported there. What is ours is that **the contract is
unwritten** — a CUDA-shaped API silent about thread safety will be assumed
thread-safe, and the failure mode here is a destroyed condition variable rather
than an error code. Until the layer underneath is fixed, the honest contract is
one thread, and it has to be stated in `include/grx/` rather than inferred.

Worth recording that our own bookkeeping came through clean, since the audit was
started expecting the opposite: `g_mem_mutex` covers the whole carve-and-record,
the stream table locks, and `launch.cpp` — which has no mutex at all — was never
implicated, because its per-call state is `thread_local`. That is evidence, not
proof; TSan sees only the interleavings that happened.

### 7.39 The c930's activation stage can change a GEMM's result, and nothing reports it — **OURS, open**

`grxDeviceProp_t.analogGemm` reports whether a GEMM on the c930 is the product
that was asked for or the photonic tile's approximation of it
(`pta_cpu_integration.md` 7.1). It reads the tile's registers and no others.

The c930 has a second thing that stands between the product and the caller. Its
activation stage, S_ACT, is in every build of the NPU core; with `ACT_CTRL.EN`
set it puts each output through a breakpoint table, and with `REQUANT` it
requantises the result. With the identity table loaded the output is unchanged,
which is how grx930 gates it. With any other table `grxblasGemmEx` would return
activated values under the name of a GEMM.

grxcp never sets that bit, so this needs somebody else to have. That is exactly
the situation `analogGemm` was made live for: the registers are read-write state
that outlives a process, and the driver has no way to know who was there before
it.

**What would close it.** `PTA_CAPS2` bit 17 already says the stage is present.
The honest forms are either a second property beside `analogGemm`, or
`grxblasGemmEx` refusing on a device whose `ACT_CTRL.EN` reads set. The second is
the smaller change and the one that cannot be ignored by a caller who does not
look. Not built: it wants a decision about whether grxcp is ever going to *ask*
for the stage, and that is `grxdnn`'s question rather than this register's.

*On the PTA chiplet this cannot arise, 2026-10-04.* Its activation stage is
asked for by the command that uses it and by nothing else
(`pta_chiplet_regmap.md` §8), so there is no register for somebody to have left
set, and a GEMM that asks for nothing returns sums. This entry stays open for
the c930, whose stage is a live bit.

### 7.40 The photonic tile can be reported and not configured — **OURS, open**

`grxDeviceProp_t.analogGemm` says what a GEMM on the c930's tile is: which
impairments are enabled, how large, on what tile. Nothing in GRXCP *sets* any of
it. The tile's registers — `PTA_IMPAIR`, `PTA_BITS`, `PTA_SEED`, the sigmas, the
model reset — are written by firmware, by a debugger, or by whoever had the
device last, and a GRXCP program finds out afterwards by reading the property.

`tests/libs/test_grxblas_pta.cpp` is the evidence. To hold `grxblasGemmEx` to
the error model it has to configure the model, and it does that by writing the
register model's CSRs directly, behind the runtime's back. That is honest for a
test — it is how another user of the device would do it — and it is not an
answer for a program.

Two consequences worth having in writing. A program cannot make its analog
result reproducible on its own: the seed is part of the configuration it does
not own. And it cannot reset drift, which is device state, so with DRIFT enabled
its answer depends on what ran before it.

**What would close it.** A call that owns the configuration for the current
device — the fields of `grxAnalogGemm_t` are very nearly its argument — together
with the model reset. Not built, deliberately: whether an application should be
able to make its own device inexact is a product question (the board plan's §8
asks whether the c930 keeps a tile at all), and the configuration call is the
wrong place to answer it by accident.

*The same of the PTA chiplet, 2026-10-04.* It is a device grxcp enumerates now
(the board plan's S4), and its gate, `tests/libs/test_grxblas_pta_chiplet.cpp`,
programs it the same way: through the twin's registers, behind the runtime. On
the chiplet the reproducibility half is sharper, because a GEMM's seed is derived
from `PTA_SEED` and an index only a seed write restarts.

### 7.41 The PTA chiplet has no path from a host — **CROSS-TEAM, open**

grxcp has a driver for the chiplet (`src/backends/pta_chiplet/pta_chiplet.cpp`),
a device type for it, and a grxBLAS route to it. None of it can reach a chiplet,
and that is not only because none has been built. Two things are missing that
are not grxcp's to supply.

**The window.** The chiplet's registers are one page of the GPU's BAR, reached
over CXL.io (`pta_chiplet_regmap.md` §1), and the GPU's driver owns the BAR. It
has no call that reads or writes that page, so the driver here reaches its
registers through a pair of hooks that only a test fills.

**The link.** Work reaches the chiplet over a die-to-die link from the GPU's copy
engine, and nothing specifies what a command on that link is (`board_icd.md` §7,
item 7). The driver's path for work is a third hook, a function call, standing
in for a protocol nobody has written.

**What a caller sees.** With the backend built and nothing attached, no PTA
device is enumerated. With a window and no link, the device is enumerated and
reported and `grxblasGemmEx` on it returns `GRXBLAS_STATUS_NOT_SUPPORTED` with C
untouched. With both, which only the digital twin provides, the operands make a
host round trip where the copy engine and the link would be, and the device
reports `GRX_BACKEND_MODEL`. In no configuration does a call succeed over a
product nobody computed.

**What would close it.** A proposal to grxgpu for the host's path, and the link's
command format from L3 and the chiplet's owners together. Then the hooks have
something to be replaced by.

*The proposal was made on 2026-10-04:*
`grxgpu/docs/proposals/pta_chiplet_host_path.md`
([kubeworkz/grxgpu#2](https://github.com/kubeworkz/grxgpu/pull/2)), open
until grxgpu answers. It asks for the registers as a range of the GPU's DCR
addresses, reached by the driver's existing register commands, and for a GEMM as
one command of the GPU's command processor with its operands in device memory,
in the simulators' command processor first. That is not the two calls on a page
of the BAR that this entry expected. The page is offered as the alternative, and
the range is recommended because the command ring orders a register write
against the work beside it, which a page cannot. It leaves the link's wire
format open, narrowed to one command and the ways it can end. Nothing above
changes until it is answered: the hooks are still all there is.

*Amended the same day* ([kubeworkz/grxgpu#3](https://github.com/kubeworkz/grxgpu/pull/3)):
the GEMM is also asked for as a member of the list of commands grxgpu's runtime
already submits under one doorbell, because the board plan's S3 found that a
call a GEMM makes the host's round trip the cost of a small network.

### 7.42 The NPU and PTA have no usable stream path — **OURS, open**

The conformance table marks `cudaStreamCreate` and the rest of the stream calls
PARTIAL on the NPU and PTA. The cause is not the same on both devices.

The PTA advertises `GRX_CAP_GEMM` only, so `make_queue` refuses it at the
capability check. The NPU advertises `GRX_CAP_STREAMS` for its MMIO doorbell
and `STATUS.DONE`, but `probe_npu_device` leaves `d.handle` null and
`make_queue` has no NPU branch. `grxStreamCreate` therefore reaches
`vx_queue_create` with a null driver handle; there is no NPU path for it to
take. The bit describes the NPU's own doorbell, not a `vx_queue_h` this runtime
can use.

- **Blocks:** every `cudaStream*` call on the NPU and PTA, and the table's
  PARTIAL status.
- **Fix:** route `make_queue` through the NPU backend, or clear
  `GRX_CAP_STREAMS` until it does. The PTA needs a stream queue, not only its
  GEMM command ring, before it can have streams.
- **Owner:** GRXCP backend layer; the c930 NPU and PTA teams supply the
  mechanism.

### 7.43 The NPU and PTA have no usable event path — **OURS, open**

The table marks `cudaEventCreate` and the rest of the event calls PARTIAL. The
PTA advertises `GRX_CAP_GEMM` only, so the capability check refuses it.

The NPU is not a device without the bit: `populate_npu_properties` sets
`GRX_CAP_EVENTS` for the completion IRQ (`o_irq`). But
`grxEventCreateWithFlags` calls `vx_event_create` with `d.handle`, and
`d.handle` is null on the NPU, so there is no driver event to create. The bit
describes the IRQ, not a `vx_event_h` this runtime can wait on.

- **Blocks:** `cudaEvent*`, and `cudaStreamWaitEvent` on those devices; the
  table's PARTIAL status.
- **Fix:** route event creation and waits through the NPU's completion IRQ, or
  clear `GRX_CAP_EVENTS` until it does. The PTA needs an event mechanism.
- **Owner:** GRXCP backend layer; the c930 NPU and PTA teams supply the
  mechanism.

### 7.44 The NPU and PTA cannot load a module — **OURS, closed: the refusal is correct**

`grxModuleLoad` and `grxModuleLoadData` refuse when `GRX_CAP_KERNEL_LAUNCH` is
absent. The NPU is a systolic array with `GRX_CAP_GEMM` and no SIMT pipeline;
the PTA advertises `GRX_CAP_GEMM` only. A `.vxbin` is code for a programmable
pipeline, so there is no kernel to load and no function for
`grxModuleGetFunction` to return. The table marks the four module calls PARTIAL.

This is not a missing feature to build. A loader on either device would
fabricate a capability, which `AGENTS.md` §3 forbids. The entry is closed by
keeping the refusal; no work item.

- **Blocks:** the CUDA module surface on the NPU and PTA, by design.
- **Owner:** GRXCP backend layer; the NPU and PTA teams own the capability
  sets.

### 7.45 The PTA has no memory of its own — **OURS, closed: the refusal is correct**

The PTA is a GEMM chiplet fed from its parent GPU's memory. It has no DDR and
no allocator, so `grxMalloc` refuses it by name rather than sending a null
handle to `vx_buffer_create`. `grxMemGetInfo` answers zero free of zero total,
which is the true answer for a device with no memory. `grxMemcpyAsync` and
`grxMemset` have no PTA device extent to act on, and `grxMallocHost` refuses
because the chiplet has no driver handle. The table marks `cudaMalloc`,
`cudaMemGetInfo`, `cudaMemcpyAsync`, `cudaMemset` and `cudaMallocHost` PARTIAL
on the PTA.

This is not a missing feature to build. An allocator on the chiplet would
fabricate a capability, and the GEMM already takes its parent's pointers
(`grxDeviceProp_t.parentDevice`). The entry is closed by keeping the refusals;
no work item.

- **Blocks:** the CUDA memory surface on the PTA, by design.
- **Owner:** GRXCP backend layer; the PTA team owns the chiplet's memory model.

### 7.46 The NPU reports its total DDR as free — **OURS, open**

`grxMemGetInfo` has no NPU memory-info call. The NPU's DDR is the SoC's DDR,
shared with the CPU, and the backend has no register that says how much of it
is free. It reports `totalGlobalMem` as free, which is true only when nothing
else has allocated. The table marks `cudaMemGetInfo` PARTIAL.

- **Blocks:** a program that sizes work from free memory; it can over-commit
  the shared DDR.
- **Fix:** add a query from the c930 or SoC side, or document the figure as an
  upper bound.
- **Owner:** GRXCP backend layer; the c930 NPU team supplies the query.

### 7.47 The NPU has no fill path — **OURS, open**

`grxMemsetAsync` has no NPU branch. It looks up the device pointer, then
resolves a stream, and the NPU has no `vx_queue_h`, so it fails. `grxMemset`
calls it and fails the same way. The table marks `cudaMemset` and
`cudaMemsetAsync` PARTIAL.

`grxMemcpyAsync` is different: `enqueue_copy` has an NPU branch that copies
synchronously through the NPU's DDR hooks, and refuses when no hooks are
attached. That path is recorded in 7.28; the table marks `cudaMemcpyAsync`
PARTIAL for it.

- **Blocks:** fill on the NPU, and any code that uses `cudaMemset` to clear a
  buffer before a GEMM.
- **Fix:** add an NPU fill through the DDR hooks, or route it through the
  NPU's doorbell when a queue exists. The copy path already shows the shape.
- **Owner:** GRXCP backend layer; the c930 NPU team supplies the DDR path.

### 7.48 A command the command processor never retires hangs the host for ever — **CROSS-TEAM, open**

A block-cycle sweep stalled, and the stall was first blamed on `sgemm_4x4` at
S=16 call 6. It is neither that kernel nor that call. A launch is posted and the
command processor never retires it, so the host waits for a completion that
never comes.

One dump settles the state, because it reads the thread list, every thread's
stack and the command processor's queue from one process, and reads them twice,
one second apart. `ci/stall_watchdog.c` takes it and
`ci/symbolize_stall_dump.py` resolves the stacks. The run was one of twelve
parallel block-graph runs beside four CPU hogs on six CPUs. All twelve
processes were still alive at 30 seconds; eleven advanced between the two
reads, and this one did not. The process held **four threads**, one of them the
watchdog that took the dump:

```
thread  stack, first read -> second read

main    vx::Event::wait_value <- vx::Queue::finish <- vx_queue_finish
        <- grxcp::sync_stream <- grxGraphLaunch <- main

worker  vortex::CommandProcessor::tick_launch
        -> vortex::CommandProcessor::tick_engine, through tick()
        <- the register-read lambda of vx_dev_init
        <- vx::Device::cp_submit_cl_ <- vx::Device::cp_submit_launch
        <- the Queue::enqueue_launch lambda <- vx::Queue::worker_loop

sim     Ramulator::HBM2::check_ready <- Ramulator::FRFCFS::get_best_request
        <- Ramulator::GenericDRAMController::tick
        <- Ramulator::GenericDRAMSystem::tick
        <- the std::async task that vx_device::make_cp_hooks() starts

watch   the dump
```

The same process's queue, the same two reads:

```
host   tail 49024 (766 commands), expected 766
CP     tail 49024 (766 seen), head 48960 (765), seqnum 765, staging 49024
ring   entry 766 at offset 0xbf40: opcode 0x06 (CMD_LAUNCH), intact
       one unretired command, nothing behind it, head-to-tail distance 0
CP     ctrl 1, error 0, eng 3 (WaitDone), launch 3 (WaitDrain), cur 0x06
       cycle 107,774,906 -> 111,856,400
```

- **No entry was overwritten.** The target number is 766, the launch's number:
  it is the last number appended and the only one the command processor has not
  retired. Its entry still holds the launch, and it sits at the head of the
  ring. An overwrite would take 1024 unretired commands, 64 KiB of backlog;
  there is one.
- **No tail update was missed.** The command processor's committed `Q_TAIL`
  equals the host's, 49024 = 49024. The doorbell reached it, and it has the
  command.
- **The command processor has the launch and does not drain it.** `eng 3` with
  `launch 3` is `EngState::WaitDone` with `LaunchState::WaitDrain`, which leaves
  only when `vortex_busy()` turns false, and both reads leave it there. Its
  cycle counter advanced 107,774,906 to 111,856,400 in that second, so it is not
  starved.
- **The simulator thread is running.** It is the fourth thread, and its top
  frames are in the memory model (`HBM2::check_ready`,
  `FRFCFS::get_best_request`, `GenericDRAMController::tick`,
  `GenericDRAMSystem::tick`) under the task that `make_cp_hooks()` starts.
  `ProcessorImpl::run()` returns only when no cluster is running and
  `SimChannelBase::inflight_count()` is zero, and it has not returned.
- **The worker is inside the command processor, not beside it.** Both reads put
  it in `CommandProcessor::tick`, called from `cp_submit_cl_`: the first in
  `tick_launch`, the second in `tick_engine`. The poll in `cp_submit_cl_` drives
  the model, and the model stays in the drain.
- **The host waits on one command's completion.** `vx::Event::wait_value` under
  `Queue::finish` under `vx_queue_finish` is that one completion, and it never
  arrives. The launch is the block's graph launch; the launch command carries
  no name, so the dump does not name the kernel the launch starts.

So neither candidate in the first version of this entry applies, and the wait
is not in the ring protocol.

**The two earlier captures agree with this one.** The `ptrace` dumps read the
same ring — tail delivered, one unretired `CMD_LAUNCH` at the head — and the
same drain state, and the three threads they found are this dump's three real
threads. The `LD_PRELOAD` capture read the same host stack tail
(`Event::wait_value` under `Queue::finish` under `vx_queue_finish`) and named
the launch it caught. Its two-thread list is the one claim this dump cannot
settle: the dump reads this stall, not that process. It does show a simulator
thread alive in a stall with the same host stack tail, so two listed threads
are not proof that the process had none. The launches differ — this dump
catches a block graph launch, the earlier capture the one-shot `sgemm_shape`
query on grxDNN's own grxBLAS handle — and both are one `CMD_LAUNCH` that never
retires.

The loop is unbounded. grxgpu's command-submission path polls the command
processor's sequence number in `for (;;)` until the register reaches the
submitted command's number, with no timeout and no iteration bound, and compares
a 32-bit register read against a 64-bit target:

```
sw/runtime/common/device.cpp
  Device::cp_submit_cl_   the single-command poll
  Device::cp_batch_end    the same poll for a batch's last command
```

If the command processor never retires a posted command, the target never
arrives. The queue worker spins for ever, the completion event is never
signalled, and the host's wait is infinite by construction. The 64-bit target
against a 32-bit read is a second way for that loop not to terminate, after
2^32 commands; at roughly a thousand per block run it is latent, not this
cause.

**It is not the wide kernel** — sweep and timing runs, no capture. The earlier
`LD_PRELOAD` capture was taken on the reference kernel's S=8 call 6 row, which
normally answers in 2.8 seconds. A `sgemm_4x4` run at S=16 call 7 did not answer
inside the sweep's 120-second bound and has no dump. The S=16 call 6 flip that
started this investigation answered in every one of more than sixty runs,
`+4418` cycles each time, sequential and parallel, and in every sweep that
completed. Those are answers and timings, not dumps.

**It needs contention** — run counts, no capture. Three queues post to one
command ring, and the loop's own comment says the lock release "still leaves a
window between iterations for other submitters to come in". The stall first
appeared at six-way CPU load, in runs that did not finish: about three in 60,
two of them inside a sweep running beside that load. On an idle machine no run
stalled. In the round that produced the dump above, twelve parallel runs beside
four CPU hogs on six CPUs were all still alive at 30 seconds: eleven advanced
between the two reads and one did not. Every stall is one launch that is never
retired, and the host then waits for it for ever.

The ring is not the suspect, and neither is the host's wait: the launch is in
the command processor's hands, and it is never declared finished while the
simulator is alive in the memory model.

- **Blocks:** the block-cycle sweep and any long run on simx. It is reported,
  not hidden: `ci/sweep_block_sgemm.py` bounds each run at 120 seconds and
  prints `failed: no answer in 120s, not priced`. A flip that stops at the
  bound leaves a stall dump, and the sweep prints its path.
- **Fix:** two parts. In the simulator, find why the launch is never declared
  finished while its simulator thread runs the memory model: the dump puts the
  command processor in `WaitDrain` on `vortex_busy()` and the simulator in the
  DRAM tick chain, one second apart. In the runtime, bound the poll and return
  an error instead of spinning. GRXCP cannot patch either and must not
  (AGENTS.md section 2).
- **Owner:** the simx simulator owners for the drain, and the grxgpu runtime
  owners for the unbounded poll. GRXCP's part is the bounded run and the report
  in `ci/sweep_block_sgemm.py`.

## 8. Where GRX-G100 is *ahead* of the reference

Worth recording, because the platform should expose these rather than
flatten itself to CUDA's surface:

1. **Timeline events.** `vx_event` is a monotonic counter with
   `wait_value`/`wait_values` — Vulkan timeline-semaphore shaped. CUDA's
   binary events are strictly weaker. `grx::event` exposes the timeline form
   natively; `grxEvent_t` is the compatibility narrowing.
2. **Transaction barriers with `expect_tx`.** `vx_barrier_expect_tx` is
   mbarrier-with-transaction-count, present today and directly usable for
   producer/consumer async-copy pipelines.
3. **Up to 5D DXA descriptors with multicast.** Broader than TMA's typical
   usage, and the cluster-contiguous LMEM contract makes multicast exact.
4. **MX / block-scaled tensor formats** (mxfp8, mxfp4) in the TCU config.
5. **A functional simulator as a first-class backend.** `grx-sanitize` and
   deterministic replay are cheap here and expensive on silicon.
6. **One command that expands a whole pass device-side** (`CMD_DRAW`, and
   the proposed `OP_DISPATCH`) — a natural substrate for a graphs-like API
   later.
