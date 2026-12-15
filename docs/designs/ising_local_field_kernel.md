# Batched Ising local-field kernel

**Status: a co-design proposal. The SIMT and tensor paths, the CPU reference,
the refusal and quantized-input tests, and the bitwise gate are built and pass
on `simx` and `rtlsim`. The hardware requests are not built.** This note holds the GRXCP software plan. The hardware
requests are in the grxgpu proposal
`grxgpu/docs/proposals/ising_local_field_hardware.md`.

**Scope.** One kernel for the inner loop of quantum-inspired optimization:
local fields and energies for a batch of Ising spin states. QAOA sampling and
simulated annealing call it after each spin update or parameter step. It adds
no public library now; [the verticals proposal](verticals.md) keeps a new
library behind a kit that needs it.

## 1. Math and precision

All matrices are column-major, as in grxBLAS.

| Symbol | Shape | Type | Meaning |
|---|---|---|---|
| `J` | `N x N` | `int8` | Symmetric coupling matrix; `J_ii = 0` |
| `h` | `N` | `int8` | Local field vector |
| `S` | `N x B` | `int8` | Candidate spins; each entry is `-1` or `+1` |

The kernel computes, for candidate `b` and spin `i`:

```
F[i,b]  = sum_j J[i,j] * S[j,b]                         int32
E2[b]   = -sum_i S[i,b] * F[i,b]
          - 2 * sum_i h[i] * S[i,b]                     int64
E[b]    = E2[b] / 2
dE[i,b] = 2 * S[i,b] * (F[i,b] + h[i])                  integer
```

`F` is the `J * S` local field. `E2` is the doubled energy. The factor 2
keeps the energy an integer for symmetric `J` with a zero diagonal. `dE` is
the energy change from flipping one spin. A caller uses `dE` for a later
update; the first kernel outputs `F` and `E2`.

`N * 127 + 127 <= 2^31 - 1` is the load-time guard. It keeps `F + h` inside
`int32`. Any `N` that passes this guard also keeps `E2` inside `int64`.

Quantization uses scales `s_J` and `s_h`:

```
J_int8 = round(J_float / s_J)
h_int8 = round(h_float / s_h)
```

An element inside the range has error at most half a quantized step. The host
packer clamps the rounded code to the range -127 to 127, so the load-time guard
still holds. Results are reported in quantized units, or converted with the
scales on the host. The kernel has no FP32 rounding: its integer result is
exact for the quantized inputs. QAOA angle updates and annealing acceptance
probabilities stay outside this kernel.

## 2. Data flow and GRXCP API map

1. **Select and check the device.** Call `grxSetDevice` and
   `grxGetDeviceProperties`. Require `GRX_CAP_KERNEL_LAUNCH`. The tensor path
   also requires `GRX_CAP_TENSOR_CORE`, `GRXBLAS_TENSOR_INT8` from
   `grxblasGetTensorTypes`, and `analogGemm.gemmIsAnalogEmulated == 0`.
   `grxGetDeviceProperties` re-reads the live analog state. Refuse the exact
   tensor path when `gemmIsAnalogEmulated` is `1` or `-1`.
2. **Pack, allocate, and copy.** Check the overflow guard and quantize on the
   host. Allocate `dJ` and `dS` with `grxMallocPhysical`, because DXA
   descriptors need physical addresses; these buffers are identity-mapped for
   kernel loads. Allocate `dh`, `dF`, and `dE2` with `grxMalloc`. Use pinned
   host staging with `grxMallocHost`, a stream from `grxStreamCreate`, and
   `grxMemcpyAsync(..., grxMemcpyHostToDevice, stream)`. A synchronous
   `grxMemcpy` is allowed where async copy is not wanted.
3. **Compute local fields.** Call `grxblasCreate`, `grxblasSetStream`, and
   `grxblasGemmEx` with `GRXBLAS_OP_N` for both operands, `m = N`, `n = B`,
   `k = N`, `alpha = 1.0f`, `beta = 0.0f`, `GRX_R_8I` for `A` and `B`,
   `GRX_R_32I` for `C`, and leading dimensions `N`. The call stages operands
   through DXA slots 0 and 1 by default. A caller with its own tensor maps
   must move grxBLAS with `grxblasSetTensorMapSlots` or avoid those slots.
   A missing tensor type or engine returns a grxBLAS error; it is never
   replaced by a silent fallback.
4. **Compute energies.** Build one `__global__` kernel with `grxcc` and call
   `grxLaunchKernel` (or use the `<<<>>>` form). Assign one warp or thread
   group per candidate column. Read `dS`, `dF`, and `dh`, reduce with native
   warp shuffle primitives, and write one `int64` value per candidate to
   `dE2`. Use `grx::shared_memory<T>()` where dynamic shared memory is
   needed, and pass its size as `sharedMem`. Use the runtime warp width, not a
   fixed 32. The kernel needs no global atomics.
5. **Complete, read back, and report.** Record events with `grxEventCreate`,
   `grxEventRecord`, `grxEventSynchronize`, and `grxEventElapsedTime`. Wait
   with `grxStreamSynchronize` or `grxDeviceSynchronize`. Copy results back
   with `grxMemcpy(..., grxMemcpyDeviceToHost)` or an async copy and a wait.
   Check every `grxError_t` and `grxblasStatus_t` with `grxGetErrorString` or
   `grxblasGetStatusString`. Report the backend (`GRX_BACKEND_SIMX`,
   `GRX_BACKEND_RTLSIM`, or silicon), `eventTimingIsDeviceSide`, the engine
   used, and `gemmIsAnalogEmulated`. Release resources with `grxFree`,
   `grxFreeHost`, `grxblasDestroy`, `grxStreamDestroy`, and
   `grxEventDestroy`. All calls stay on one host thread.

## 3. Engines and refusals

The wrapper selects one of two explicit engines:

- **Tensor path:** `grxblasGemmEx` int8 to int32 for `F`, then the energy
  kernel. A tensor request on a device without INT8 tensor support returns
  `grxErrorNotSupported`.
- **SIMT path:** one kernel computes both `F` and `E2` by reductions. It
  uses ordinary `grxMalloc` buffers. The wrapper runs it only when the caller
  asks for this path or explicitly permits it, and it reports that choice.

The tensor path gate needs an installed sysroot with `VX_CFG_TCU_INT8_ENABLE`
enabled (see the grxgpu proposal). On a device that does not report INT8, the
gate says so and skips only the tensor cases. There is no hidden fallback
between the two paths.

## 4. GRXCP software plan

1. **Host packer and CPU reference.** Quantize with `s_J` and `s_h`, enforce
   the field guard, pack column-major inputs, and compute `F` and `E2` in
   exact integers on the CPU.
2. **Kernel and wrapper.** Implement both engine paths, capability checks,
   buffer management, stream ordering, timing, and error mapping.
3. **Tests and gates.** Hold the CPU reference to bitwise equality for `F`
   and `E2` on small and boundary shapes. Test both engines alone and against
   each other. Test the overflow refusal, the half-step quantization bound,
   the missing-INT8 refusal, and the analog-flag refusal. Run on `simx` and
   `rtlsim` and require parity. Report timing with the backend and timing
   flag; make no wall-clock claim without silicon data. The SIMT and tensor
   paths, the refusal tests, and the half-step quantization bound are in
   `tests/kernels/ising/` and pass on both backends.
4. **Boundary.** GRXCP does not patch grxgpu source. The sysroot, TCU/DXA
   validation, and concurrency requests go through the grxgpu proposal.

## 5. Out of scope

- QAOA parameter optimization, annealing acceptance and PRNG, sparse `J`,
  and parallel spin updates with conflict checks.
- The INT4 coupling path, until grxgpu validates the hardware and GRXCP adds
  the packing and GEMM type.
- FP64, a new public library, or a public installed header.
