# tools/showcase

Phase S0 of [`docs/designs/simulation_showcase_plan.md`](../../docs/designs/simulation_showcase_plan.md):
the fixed six-sample workload, the record format, the recorder and the checker.

- `workload.json` — the six CUDA samples the showcase shows, in order.
- `record.sh` — builds one sample with `grxcc`, runs it on a model backend,
  and writes its record and trace.
- `check.py` — validates a record against its source and trace, then re-runs
  the sample and compares every field the run decides.

The record is data, not a claim. A cycle count in it comes from a model, and the
site that shows it must say so.

## The workload

| sample | source | what it shows |
|---|---|---|
| `01_vector_add` | `tests/cuda_samples/01_vector_add.cu` | the first CUDA program anybody writes |
| `02_matrix_mul_shared` | `tests/cuda_samples/02_matrix_mul_shared.cu` | a tile staged in static `__shared__` memory |
| `04_warp_shuffle_reduce` | `tests/cuda_samples/04_warp_shuffle_reduce.cu` | warp shuffle reduction with `warpSize` |
| `05_transpose_shared` | `tests/cuda_samples/05_transpose_shared.cu` | a coalesced transpose with bank-conflict padding |
| `07_streams_events` | `tests/cuda_samples/07_streams_events.cu` | two streams, an event across them, ordering and result |
| `10_cooperative_groups` | `tests/cuda_samples/10_cooperative_groups.cu` | cooperative groups tile reduction |

`11_histogram_atomics.cu` is not in the workload. On a build with no A extension
it refuses to compile, and that refusal is correct; phase S0 adds it later as a
separate refusal record, not as a sample that passed.

## Recording a sample

```sh
export VORTEX_PATH=<installed GRX-G100 sysroot>
tools/showcase/record.sh --grxgpu <path> --tooldir <path> \
    --out build-showcase/records 01_vector_add
```

The recorder writes `01_vector_add.json` and `01_vector_add.trace.json` in the
output directory. It compiles the runtime, `grxcc`, `grx-prof` and `grx-smi`
into `build-showcase/` (or the directory given with `--build`), and rebuilds
them whenever their sources change. The sample runs twice: once plainly, for
its own stdout, stderr and exit code; once under `grx-prof`, for the trace.

The backend is `simx` by default; `--backend rtlsim` records on the other model.

## The record format

One JSON file per run, schema 1. Every top-level field is required, and no
other top-level field is allowed.

| field | contents |
|---|---|
| `schema` | `1` |
| `sample` | name from `workload.json` |
| `source` | `path` (repository-relative) and `sha256` of the `.cu` file |
| `backend` | `simx` or `rtlsim`, the model that ran it |
| `build` | `sha` (the GRXCP commit) and `dirty` (true if tracked files differ from that commit) |
| `grxcc` | `sha256` of the `grxcc` binary that compiled the sample |
| `sysroot` | `version` from `vortex-runtime.pc`, `device_configs` (or null), and `toolchain` (the first line of `clang --version`, or null) |
| `device` | the first device object from `grx-smi --json`, unedited |
| `recorded_at` | UTC time, `YYYY-MM-DDTHH:MM:SSZ` |
| `result` | `exit_code`, `pass`, `mark`, `stdout`, `stderr` |
| `launches` | one object per launch in the trace: `name` and `cycles` |
| `trace` | `path` beside the record, and `sha256` of the trace file |

`grxcc` has no version flag, so its identity is the commit in `build.sha` plus
the binary's digest. `toolchain` names the clang the toolchain was built from.

**The pass mark.** A sample passes when its exit code is 0 and the last
non-empty line of its stdout starts with `PASSED`. `mark` is that line. This is
the rule `tests/cuda_samples/README.md` states: each sample checks computed
values against a host reference and prints `PASSED` or `FAILED`.

**Launches.** Each launch slice in the `grx-prof` trace (category `launch`)
becomes one entry. `cycles` is the slice's `device.cycles` counter; it is
`null` when the backend reports no counters, never 0 in place of absent. The
name is the kernel name the runtime reports. The trace's `ts` and `dur` fields
are host-clock time and change on every run, so the trace digest covers the
published file only.

## Checking a record

```sh
tools/showcase/check.py build-showcase/records/01_vector_add.json \
    --grxgpu <path> --tooldir <path>
```

The static checks run first. They open every file the record names: the source
digest, the trace digest, the launches against the trace's launch slices, and
the pass mark against stdout and the exit code. A hand-edited cycle count,
pass or stdout that disagrees with the trace or with the other fields fails
here.

The re-run then records the same sample again into a temporary directory and
compares every field the run decides: `source`, `backend`, `build`, `grxcc`,
`sysroot`, `device`, `result` and `launches`. `recorded_at` and the trace
digest are excluded, because both differ between two identical runs. A hand
edit that rewrote a field and its cross-references still fails here.

`--static` stops after the static checks, for a machine with no toolchain.

## What the checker does not prove

- It does not prove the record came from an unmodified tree: `build.dirty`
  reports the tree state, and a dirty record says so.
- It does not compare against another build. A record from another commit is
  checked statically or not at all; cycles are only comparable within one
  build, as the plan's S0 risk says.
- It does not prove the sample's own check is right. The sample's host
  reference is what `tests/cuda_samples/` is for.
- A passing re-run on `simx` measures the model. It is not a claim about
  silicon.
