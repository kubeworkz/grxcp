# The wake-word kit

**Status: a plan with a measured M1. M1 has run on the PTA twin. M2 is not
built. The targets below are proposals unless a measured line says otherwise.**

## 1. Why this kit first

The four start-now verticals are audio, vision, LLM and robotics. Audio is the
smallest, and it proves the PTA, the engine that distinguishes this platform,
and the TCU. Fixed-weight int8 and fp16 models, a recorded dataset and a
host-fed stream are enough.
Vision needs conv2d and an ONNX Runtime provider; LLM needs attention and
memory; robotics needs ROS 2 and a real-time I/O path. Audio is the shortest
path to a measured number on the PTA.

This plan refines the audio sketch in [the ten verticals](verticals.md) §4.3.
That sketch put the DS-CNN on the PTA and Whisper-tiny on the TCU. Here the PTA
runs a small int8 MLP, because the tile is an int8 GEMM engine with no
convolution and no kernel launch, and the TCU runs the DS-CNN in fp16.
Whisper-tiny is not in this kit: this kit is one wake word and 12 classes, and
Whisper is a speech recogniser.

## 2. Owner

Owner: the GRXCP libraries lead. Co-owner: the PTA calibration lead. The
kickoff records both names and the date. The owner signs the limits page and
the evidence bundle.

## 3. Models and data

| Model | Role | Engine | Notes |
|---|---|---|---|
| M1 | PTA proof | PTA | A small int8 MLP on flattened MFCC frames, with two hidden layers and 12 outputs. The model card fixes the width; the measured width is 40-32-16-12. |
| M2 | Product accuracy | G100 TCU (fp16) | The DS-CNN topology of the MLPerf Tiny keyword-spotting reference, fp16 weights and activations, 12 classes. It is not an MLPerf Tiny submission and makes no int8 claim. The model card fixes the topology, licence and float reference. |

M1 runs on the PTA with its weights resident on the tile; its operands come
from the parent GPU's memory, because the tile has none.

M2 runs on the G100 TCU in fp16. Standard and pointwise convolutions are
im2col on the G100, then `grxblasGemmEx` with fp16 A and B and fp32 C; the kit
owns im2col and the conversion at each layer boundary. Depthwise convolutions
are a kit-owned kernel on the G100 SIMT cores: it converts fp16 to fp32,
computes in fp32 and stores fp16, because the SIMT core's fp16 arithmetic is
not established and `grx::wmma::half` is storage, not arithmetic. The kit owns
those conversion helpers and gates them. No NPU, PTA or host fallback.

**Why fp16 now.** The four paths were compared before this choice:

| Path | Status today | Verdict |
|---|---|---|
| TCU int8 | Software built; the current sysroot has `VX_CFG_TCU_INT8_ENABLE` off | Needs a sysroot rebuild, then int8 calibration and requantization. Later variant. |
| TCU fp16 | On in every build this project makes (cuda_mapping.md 7.19); the fp16 GEMM gate passes on rtlsim | **M2 now.** No sysroot work and no int8 calibration. |
| NPU (c930) | Design-stage; int8 GEMM only; no kernel launch | Cannot carry conv or depthwise alone, and it is a different device. Reject. |
| M1 only | PTA twin and golden file exist | One model, no TCU proof, and the kit contract requires two or three. M1 stays the first milestone. |

The fp16 type is in the configuration this project builds
(cuda_mapping.md 7.19), so M2 can produce a measured result on the current
sysroot. The int8 path is a build-time choice and the current sysroot has it
off, so an int8 M2 refuses today. Once a sysroot with
`VX_CFG_TCU_INT8_ENABLE` exists, int8 becomes the next variant and keeps the
exact integer gate; it is not this kit's gate.

**Exact refusal.** At startup M2 calls `grxblasGetTensorTypes`. If the call
fails or the mask lacks `GRXBLAS_TENSOR_FP16`, it prints exactly:

```
wake-word: M2 requires the G100 TCU fp16 path; this device reports no fp16 tensor type. Refusing.
```

and exits 2. If `grxblasGemmEx` returns `GRXBLAS_STATUS_NOT_SUPPORTED` or
`GRXBLAS_STATUS_ARCH_MISMATCH`, it prints:

```
wake-word: M2 requires the G100 TCU fp16 path; grxblasGemmEx returned <status>. Refusing.
```

and exits 2. It never falls back to int8, the NPU, the PTA or the CPU.

Data: Speech Commands v2, 12 classes, fixed split. A held-out negative set of
background noise and non-wake speech measures false accepts. The dataset
licence and checksum are recorded. Preprocessing is the reference front end,
fixed and versioned.

The first version takes a recorded stream from the host. The board plan
specifies no audio I/O; a microphone path is a later addition.

## 4. Benchmark

One command on the developer board, batch one, from a clean checkout. M1 and
M2 are reported separately.

| Metric | Method | Evidence |
|---|---|---|
| Accuracy | Top-1 on the fixed 12-class validation split; false accepts per hour at a fixed false-reject rate on the negative set | E2 |
| Latency | From the end of the model's input window to the decision; p50/p95/p99; window and hop fixed in the model card | E3 |
| Throughput | Inferences per second; real-time factor against the hop | E3 |
| Memory | Model bytes, activation peak, PTA tile usage for M1 and TCU tile usage for M2 | E4 |
| Energy | Joules per inference from a board rail, or a signed "not measured" | E7 |
| Determinism | Same input twice, same output hash; simx and rtlsim agree | E6 |

The operating point is fixed in the model card before the first measured run.

## 5. Gates

Each gate is pass or fail. The numbers are the proposal; the kickoff can change
them before the first run, not after.

| Gate | Pass condition |
|---|---|
| G1 Accuracy | M1 and M2 each stay within 1.0 point of their own float reference on the same split; M2's fp16 GEMMs stay inside the ULP bound the model card states; false accepts per hour at the chosen operating point are no more than 2× the reference. |
| G2 Latency | p95 ≤ the hop period (real-time factor ≤ 1.0) on the developer board; the hop is fixed in the model card. |
| G3 PTA | Every M1 PTA GEMM reports `analogGemm`; each layer's sums match the M1 golden file generated from the error model bit for bit, and `tests/libs/test_grxblas_pta.cpp` still holds `tests/libs/pta_gemm_golden.txt` for the library gate; calibration drift stays inside the band the error model states. |
| G4 Determinism | Two runs on the same input give the same output hash; simx and rtlsim agree. |
| G5 Memory | Model and activation peak fit the board's measured ceiling with 20% headroom. |
| G6 Honesty | No silent fallback; every new gap is in the gap register; no "CUDA support" claim. |
| G7 Packaging | Clean checkout, one command, dataset checksum; runs on the developer board. |

### M1 measured on the twin (2026-12-11)

M1 ran on the PTA chiplet's digital twin at 128x64 and 256x64. The fixture is
synthetic: 12 classes of 4 x 10 band patterns, 480 frames to train and 240 held
out. Speech Commands v2 is not in this tree. These are pipeline numbers, not a
speech accuracy, and the bundle says so on every page. Each layer's ADC shift is
fitted on the 480 training frames only, so the held-out frames do not choose the
setting that is scored on them.

| Run | Float reference | int8 CPU | PTA | G1 |
|---|---|---|---|---|
| 128x64, v1 board allowances | 91.25% | 91.25% | 87.50% | **not met**, 3.75 points down |
| 128x64, quantizers only | 91.25% | 91.25% | 90.42% | met, 0.83 points down |
| 256x64, v1 board allowances | 91.25% | 91.25% | 87.50% | **not met**, 3.75 points down |

The golden diff is clean: 0 of 2880 final sums differ from the model, and 0 of
7680, 3840 and 2880 layer sums differ on the three layers. Each run issues three
GEMMs, indices 0..2, and every one reports `analogGemm` with the tile present,
`calibrationValid` 0, `loopModes` 0 and no ADC saturations. Drift is off, so the
run has no calibration interval.

The finding is the red row: the v1 budget costs 3.75 points on a 40-input MLP,
and G1 allows 1.0. The quantizer-only run isolates the path from that noise and
lands inside the gate. The next step is a wider model or a budget decision, not
a wider gate. The board plan's version 1 allowances are unchanged.

Evidence is in build-mock/wake-word-m1, build-mock/wake-word-m1-quant and
build-mock/wake-word-m1-256x64: E2_accuracy.txt, E5_pta.txt, analog_gemm.log,
golden_diff.txt, the golden and device files, and manifest.txt. Each manifest
names `tests/libs/wake_word_m1_train.txt` with its frame count, as the input
that fixes the ADC shifts. The runs are from `tests/libs/test_wake_word_m1.cpp`;
the training frames, the held-out frames and the model come from
`tests/libs/wake_word_m1_fixture.py`.

## 6. Evidence bundle

The kit is done when the bundle exists and the owner signs it.

| Evidence | Contents |
|---|---|
| E1 Model card | Both models: topology, parameters, licence, checksum, training data, float reference, preprocessing, window and operating point. |
| E2 Accuracy report | Top-1, per-class results, confusion, false-accept/false-reject curve, split hash, and the fp16 error against the fp32 reference. |
| E3 Latency report | p50/p95/p99, real-time factor, board, clock, warmup, variance, and the grx-prof trace. |
| E4 Memory report | Model bytes, activation peak, measured ceiling. |
| E5 PTA report | Golden diff, calibration state, drift over the run, analogGemm log. |
| E6 Determinism report | Replay hashes and the simx/rtlsim comparison. |
| E7 Energy report | A rail measurement, or a signed "not measured" with the reason. |
| E8 Manifest | Commit, toolchain, dataset checksum, command, logs. |
| E9 Limits page | What the kit refuses and why. |
| E10 Gap entries | Anything new, in the gap register. |

## 7. Limits

The first version is 16 kHz mono, one wake word, 12 classes, and a recorded
stream. M1's measured run uses a synthetic fixture, not recorded speech, so its
top-1 is not a speech result. It does not train, does not decode a live microphone, and does not
claim a power figure without a rail measurement. M2 is fp16: it is not an int8
result and not an MLPerf Tiny submission. It needs the TCU fp16 path, which the
current sysroot has; if the device does not report fp16, M2 refuses. An int8
variant needs a sysroot built with `VX_CFG_TCU_INT8_ENABLE` and is not covered
by this kit. The PTA path is the error-model twin until silicon exists; the
report says so. M1 runs on the PTA twin. A model outside the two tested ones is
not covered.

## References

- [The ten verticals](verticals.md) — why audio is one of the four
- [Board program plan](board_program_plan.md) — the board plan specifies no
  audio I/O
- [CUDA to GRXCP mapping](cuda_mapping.md) — the gap register
- [grxBLAS contract](../../include/grx/grxblas.h) — the int8 pairing and the
  refusal
- `tests/libs/pta_gemm_golden.txt` — the analog gate
