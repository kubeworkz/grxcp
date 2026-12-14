# Simulation showcase plan

**Status:** Active plan. S0 is complete on `simx`. S1 is in progress: the gate,
the bundle and the publish path are built, and a clean `simx` bundle is
published; `rtlsim` is not available in this sysroot. S2 and S3 are not started.
**Companions:** [`grxcp_roadmap.md`](grxcp_roadmap.md),
[`cuda_mapping.md`](cuda_mapping.md),
[`developer_interface.md`](developer_interface.md),
[`conformance.md`](../conformance.md).

The showcase runs CUDA programs on the GRX-G100 model and shows what happened.
The site is gridworkz.com. This repository publishes the record; the site
renders it. The record is data, not a claim: it says which build ran, on which
backend, and what the model printed.

---

## 1. What the showcase is

- A fixed set of programs from `tests/cuda_samples/`, compiled by `grxcc` with
  no edit except the compat header, and run on `simx` and `rtlsim`.
- For each program: the source, the output, the pass mark, the device
  properties, the cycles per launch, and a `grx-prof` trace.
- One library run, so the site can show the tensor path beside the SIMT path:
  the sgemm and GemmEx cycle table from `tests/bench/gemm_cycles.cpp`.
- One sanitizer run, so the site can show a planted bug found at its line.

The showcase is evidence of what the platform does today. It is not a support
statement, and it is not a benchmark of silicon.

## 2. The decision: recorded runs first

`simx` is a large C++ program with threads and files. A WebAssembly build of
the whole simulator is a research project, not a first step. So the first three
phases record real runs and publish them. A live module is phase S3, and it
must earn its place by measurement.

The publishing pattern already exists in `tools/pta-web/`. `build.sh` builds the
canary harness natively and with emcc. `compare.sh` runs the same rows three
ways and fails unless all three print the same bytes. The workflow
`.github/workflows/pta-web.yml` publishes a passing build to a branch, with a
`manifest.json` of digests, and a page loads it from raw.githubusercontent.com.
The showcase copies that shape: build, compare, publish only on a pass.

```
 S0 workload and record format
   │
   ▼
 S1 recorder, gate, publish
   │
   ▼
 S2 the site renders the record
   │
   ▼
 S3 live simulation, if it earns it
```

---

## Phase S0 — Workload and record format (≈2 engineer-weeks)

**Scope.** Choose what the showcase shows, and write down what a run is.

- Six samples, in the order a reader should meet them:
  `tests/cuda_samples/01_vector_add.cu`,
  `tests/cuda_samples/02_matrix_mul_shared.cu`,
  `tests/cuda_samples/04_warp_shuffle_reduce.cu`,
  `tests/cuda_samples/05_transpose_shared.cu`,
  `tests/cuda_samples/07_streams_events.cu`,
  `tests/cuda_samples/10_cooperative_groups.cu`.
- One library run: the sgemm and GemmEx table from
  `tests/bench/gemm_cycles.cpp`, with the configuration attached.
- One sanitizer run: a planted out-of-bounds write, reported at its line.
- The record format. One JSON file per run, with these fields:
  sample name, source path, source digest, backend, build SHA, `grxcc` and
  sysroot versions, device properties, stdout, exit code, pass mark, launches
  (name, cycles), and the trace path. A bundle is a `manifest.json` plus one
  record per run.
- The recorder and its checker. `tools/showcase/record.sh` runs one item on the
  chosen backend and writes the record and the `grx-prof` trace: a sample is
  built with `grxcc`, the library run links `tests/bench/gemm_cycles.cpp`
  against grxBLAS, and the sanitizer run puts the instrumented kernel under
  `grx-sanitize`. `tools/showcase/check.py` re-runs the item and compares every
  field a run decides. The six samples and the two runs are fixed in
  `tools/showcase/workload.json`, and `tools/showcase/README.md` is the format.

**Exit gate.** The recorder writes a record for
`tests/cuda_samples/01_vector_add.cu` on `simx`. A checker re-runs the sample
and compares the record. It passes when stdout and cycles agree, and it fails
when one field is changed by hand. The failure is watched before the gate is
believed.

**Risk.** Cycles move when the image relinks. A record is therefore compared
only against a run of the same build SHA, and the SHA is in the record. A
record from another build is shown, not compared.

---

## Phase S1 — Recorder, gate, publish (≈3 engineer-weeks)

**Scope.** Record the whole workload on both backends, gate it, and publish it.

- Record every item in the S0 workload on `simx` and on `rtlsim`.
- A SHOWCASE GATE in `ci/run_real.sh`, beside the CUDA SAMPLES GATE. It
  validates the bundle, requires every sample to report PASSED, and re-runs one
  sample to prove the recorder still reproduces its own record.
- A workflow that publishes a passing bundle to a `showcase` branch, with the
  build SHA, tool versions and file digests in `manifest.json`. A failing gate
  publishes nothing, the same rule as the PTA web module.
- The gate's own control: a bundle with one planted wrong number must fail it.

**Exit gate.** The SHOWCASE GATE passes on `simx` and on `rtlsim`, and the
published bundle validates against the format. A planted bad record fails the
gate, and the failure is watched.

**Risk.** `rtlsim` is much slower than `simx`. Keep the workload to the six
samples, and do not add a sample that takes minutes on RTL.

---

## Phase S2 — The site renders the record (≈4 engineer-weeks)

**Scope.** gridworkz.com loads the bundle and shows it. The site is a separate
codebase; the contract between the two is `manifest.json` and the records.

- One page per sample: the CUDA source, the output, the pass mark, a cycle bar
  chart per launch, the trace, and the device properties.
- A banner on every page: the numbers come from a model, the backend is named,
  the build SHA is shown, and the date is shown.
- The conformance rate, from `docs/conformance.md`, beside the samples.
- A link from each sample to the gap register entry that decides what it can
  show, where one exists.

**Exit gate.** A checker compares every number on a page with the bundle and
fails on a difference. A page that shows a bundle older than the published
manifest fails. Every number on the page carries its build SHA and backend.

**Risk.** The site can drift from the bundle. The checker is the answer: the
page does not compute a number the bundle does not carry.

---

## Phase S3 — Live simulation, if it earns it (≈6 engineer-weeks)

**Scope.** One of two things, chosen by measurement rather than preference:

- a WebAssembly build of one small deterministic kernel plus the host runtime,
  run in a worker, the way `tools/pta-web/run-web.mjs` runs the canary; or
- a scrubber over a recorded trace, which is cheaper and shows less.

**Exit gate.** The browser output is byte-identical to the native run, using
the `compare.sh` pattern. Module size and run time are measured and published.
If the module misses the budget, the phase is closed as not taken, and the
measurement that closed it is recorded here.

**Risk.** Size, threads and file access. The canary harness is a small C
program; the runtime is not. This phase is allowed to end in a recorded "no".

---

## Honesty rules

These follow AGENTS.md section 3, applied to a public page.

- **A model number is labelled a model number.** A cycle count from `simx` is
  what the model does. It is never quoted as hardware performance, and the page
  says so on every page that shows one.
- **Publish the pass rate.** The rate in `docs/conformance.md` goes on the
  site, and it goes up over time. Hiding it helps nobody.
- **No "CUDA support" claim.** The samples are evidence that eleven programs
  compile and run. They are not a support statement, and the page does not make
  one.
- **A refusal is shown as a refusal.** `tests/cuda_samples/11_histogram_atomics.cu`
  does not compile on a build without the A extension. That is the correct
  result, and the showcase does not hide it or replace it with a demo.
- **Every new gap goes in the gap register.** If a showcase item needs a
  behavior the platform lacks, it is added to `cuda_mapping.md` section 7 with a
  status and an owner before the item ships.
- **A record is reproducible or it is not published.** Build SHA, tool
  versions, backend and date are in the manifest. A record that cannot be
  reproduced is removed, not annotated.
- **No hand-edited record.** Regenerate it. A hand edit is a fabricated result.
- **The site computes nothing.** It renders what the bundle carries. A number
  the bundle does not carry does not appear.

## What this does not build

- No new runtime feature, library or kernel.
- No change to a gate or a threshold.
- No claim about silicon, and no performance comparison with any other device.
- No live simulator in the first three phases.

## Open questions

1. Where does the site code live, and who owns it? This plan assumes a separate
   repository that reads the published bundle.
2. Does the showcase publish on every commit to `main`, or on a tag? Every
   commit is more honest and more work; a tag is cheaper and can go stale.
3. Which trace format does the site render? `grx-prof` writes Perfetto JSON,
   which a browser can read without a plugin.

## Status

| Phase | State |
|---|---|
| S0 workload and record format | six-sample workload recorded on `simx`, with the library run and the sanitizer run |
| S1 recorder, gate, publish | gate, bundle and publish path built; clean `simx` bundle published; `rtlsim` skipped (no backend in this sysroot) |
| S2 the site renders the record | not started |
| S3 live simulation | not started, and optional |
