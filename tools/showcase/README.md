# tools/showcase

Phase S0 of [`docs/designs/simulation_showcase_plan.md`](../../docs/designs/simulation_showcase_plan.md):
the fixed workload, the record format, the recorder and the checker.

- `workload.json` — what the showcase shows, in order: six CUDA samples, one
  library run and one sanitizer run.
- `record.sh` — builds and runs one item on a model backend, and writes its
  record and trace.
- `check.py` — validates a record against its source and trace, then re-runs
  the item and compares every field the run decides.

The record is data, not a claim. A cycle count in it comes from a model, and the
site that shows it must say so.

## The workload

| item | kind | source | what it shows |
|---|---|---|---|
| `01_vector_add` | sample | `tests/cuda_samples/01_vector_add.cu` | the first CUDA program anybody writes |
| `02_matrix_mul_shared` | sample | `tests/cuda_samples/02_matrix_mul_shared.cu` | a tile staged in static `__shared__` memory |
| `04_warp_shuffle_reduce` | sample | `tests/cuda_samples/04_warp_shuffle_reduce.cu` | warp shuffle reduction with `warpSize` |
| `05_transpose_shared` | sample | `tests/cuda_samples/05_transpose_shared.cu` | a coalesced transpose with bank-conflict padding |
| `07_streams_events` | sample | `tests/cuda_samples/07_streams_events.cu` | two streams, an event across them, ordering and result |
| `10_cooperative_groups` | sample | `tests/cuda_samples/10_cooperative_groups.cu` | cooperative groups tile reduction |
| `library_gemm_cycles` | library | `tests/bench/gemm_cycles.cpp` | the sgemm and GemmEx cycle table per shape |
| `sanitizer_oob_write` | sanitizer | `tests/kernels/sanitize/kernel.cpp` | a planted out-of-bounds write, found at its line |

`11_histogram_atomics.cu` is not in the workload. On a build with no A extension
it refuses to compile, and that refusal is correct; S0 adds it later as a
separate refusal record, not as a sample that passed.

## Recording an item

```sh
export VORTEX_PATH=<installed GRX-G100 sysroot>
tools/showcase/record.sh --grxgpu <path> --tooldir <path> \
    --out build-showcase/records 01_vector_add
tools/showcase/record.sh --grxgpu <path> --tooldir <path> \
    --out build-showcase/records library_gemm_cycles
tools/showcase/record.sh --grxgpu <path> --tooldir <path> \
    --out build-showcase/records sanitizer_oob_write
```

The recorder writes `<item>.json` and `<item>.trace.json` in the output
directory. It compiles the runtime, `grxcc`, `grx-prof`, `grx-smi` and
`grx-sanitize` into `build-showcase/` (or the directory given with `--build`),
and rebuilds them whenever their sources change. Sample and sanitizer sources
are compiled from the repository root with relative paths, so a record does not
depend on where the checkout lives. Every item runs twice: once
plainly, for its own stdout, stderr and exit code; once under `grx-prof`, for
the trace and the per-launch cycles. The backend is `simx` by default;
`--backend rtlsim` records on the other model.

What the plain run is depends on the kind:

- **sample** — compiled from the `.cu` file by `grxcc` and run.
- **library** — `tests/bench/gemm_cycles.cpp` linked against grxBLAS, with
  `grxlibs_kernels.vxbin` built from `src/libs/kernels_all.cpp` beside the
  binary, the same way the full gate runs it. The configuration is attached
  through `device`, `sysroot.device_configs` and the shape table in `stdout`.
  The bench prints its own verdict, `FAILED (1)` on this sysroot, because the
  phase-3 exit gate is red on purpose; the record shows that verdict as it is.
- **sanitizer** — the kernel built with `ci/build_kernel.sh --sanitize` and
  `tests/kernels/sanitize/main.cpp` run under `grx-sanitize` with scenario
  `oob-write`. `stdout` is the driver's output and `stderr` is the sanitizer's
  located finding report. The profiled run puts `grx-sanitize` under
  `grx-prof`, so the trace carries the instrumented launch's cycles.

## The record format

One JSON file per run, schema 1. Every top-level field is required, and no
other top-level field is allowed. All three kinds use the same fields.

| field | contents |
|---|---|
| `schema` | `1` |
| `sample` | item name from `workload.json` |
| `source` | `path` (repository-relative) and `sha256` of the source file |
| `backend` | `simx` or `rtlsim`, the model that ran it |
| `build` | `sha` (the GRXCP commit) and `dirty` (true if tracked files differ from that commit) |
| `grxcc` | `sha256` of the `grxcc` binary in the build directory |
| `sysroot` | `version` from `vortex-runtime.pc`, `device_configs` (or null), and `toolchain` (the first line of `clang --version`, or null) |
| `device` | the first device object from `grx-smi --json`, unedited |
| `recorded_at` | UTC time, `YYYY-MM-DDTHH:MM:SSZ` |
| `result` | `exit_code`, `pass`, `mark`, `stdout`, `stderr` |
| `launches` | one object per launch in the trace: `name` and `cycles` |
| `trace` | `path` beside the record, and `sha256` of the trace file |

`grxcc` has no version flag, so its identity is the commit in `build.sha` plus
the binary's digest. `toolchain` names the clang the toolchain was built from.

**The pass mark and pass rule.** `mark` is the last non-empty line of the
stream that carries the verdict, and `pass` follows the rule for the item's
kind:

| kind | verdict stream | `pass` is true when |
|---|---|---|
| sample | stdout | exit code is 0 and `mark` starts with `PASSED` |
| library | stdout | exit code is 0 and `mark` starts with `PASSED` |
| sanitizer | stderr | exit code is not 0, `stderr` carries a `=== grx-sanitize:` report, and `mark` matches `grx-sanitize: N finding(s)` |

For a sample this is the rule `tests/cuda_samples/README.md` states: the program
checks computed values against a host reference and prints `PASSED` or `FAILED`.
`pass` is false for a run whose verdict is failure or a refusal; the record
still holds what happened.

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
the pass mark against the verdict stream and the exit code. A hand-edited cycle
count, pass or verdict stream that disagrees with the trace or with the other
fields fails here.

The re-run then records the same item again into a temporary directory and
compares every field the run decides: `source`, `backend`, `build`, `grxcc`,
`sysroot`, `device`, `result` and `launches`. `recorded_at` and the trace
digest are excluded, because both differ between two identical runs. A hand
edit that rewrote a field and its cross-references still fails here.

One sample prints a host-clock duration, which cannot repeat: `07_streams_events`
ends with `(637.150 ms elapsed)`. Its workload entry names that span in
`stdout_volatile`, and the re-run comparison masks the number in `stdout` and
`mark` before comparing them. The record keeps the number the run printed. The
sample itself says the time is reported, not claimed.

`--static` stops after the static checks, for a machine with no toolchain.

## The bundle

`tools/showcase/bundle.py` turns a directory of records into a bundle: the
records and traces, plus a `manifest.json` with the backend, the build SHA, the
`grxcc` digest, the sysroot version and toolchain, and a digest for every file.
The SHOWCASE GATE in `ci/run_real.sh` builds one bundle per backend it can open,
validates it, and re-runs one sample. Validation requires every sample to pass,
the sanitizer run to find its planted bug, and the library run to be recorded;
the library's own verdict is the bench's, and it is red on this sysroot by
design.

```sh
python3 tools/showcase/bundle.py build --records build-showcase/records \
    --out build-showcase/bundle --backend simx
python3 tools/showcase/bundle.py validate --bundle build-showcase/bundle
```

## Publishing

`tools/showcase/publish.sh` validates each bundle again, then replaces the
`showcase` branch with one commit holding `<backend>/` for every bundle, a
top-level `manifest.json` naming the backends, and a README. A bundle that does
not validate is never published. A bundle whose manifest says `build.dirty` is
true is refused: a dirty record is not reproducible from its source commit.
`--allow-dirty` overrides the refusal for a private test branch, and the branch
README then says the record is not reproducible.

```sh
bash tools/showcase/publish.sh \
  --bundle build-real/showcase/simx/bundle \
  --bundle build-real/showcase/rtlsim/bundle
```

The branch is force-pushed, the same rule as the PTA web module: the branch is
generated, not edited.

### Publishing a clean replacement

The public branch needs a bundle from a clean tracked tree. Commit or restore
every tracked change first; untracked build output does not make a record dirty,
because `record.sh` checks tracked files only.

```sh
git status --porcelain --untracked-files=no   # must print nothing
GRXGPU=<path> TOOLDIR=<path> bash ci/run_real.sh --only showcase
python3 -c 'import json; [print(b, json.load(open(f"build-real/showcase/{b}/bundle/manifest.json"))["build"]["dirty"]) for b in ("simx", "rtlsim")]'
bash tools/showcase/publish.sh \
  --bundle build-real/showcase/simx/bundle \
  --bundle build-real/showcase/rtlsim/bundle
```

The third command must print `simx False` and `rtlsim False`. If either prints
`True`, the tree is still dirty; do not publish. Pass every available backend
bundle to publish them together.

## The Showcase workflow runner

The Showcase workflow in `.github/workflows/showcase.yml` is manual only. It
runs on a self-hosted runner with the labels `self-hosted` and `grxgpu`. The
job records the workload, validates both bundles and publishes them to the
`showcase` branch. A repository runner serves one repository, so `grxcp` needs
its own runner.

### What the runner needs

The runner host needs Linux, systemd, and:

- An installed GRX-G100 sysroot with both `simx` and `rtlsim`, built by
  `ci/build_sysroot.sh` with `--rtlsim`.
- A GRX-G100 source checkout. The recorder uses it to build kernels.
- The device toolchain in a tool directory, with `llvm-vortex`. To rebuild the
  sysroot, it also needs `verilator` and `cmake`. `ci/build_sysroot.sh` finds
  cmake under the tool directory when PATH lacks it.

Set these three paths for the runner:

| variable | points at |
|---|---|
| `VORTEX_PATH` | the installed sysroot |
| `GRXGPU` | the GRX-G100 checkout |
| `TOOLDIR` | the tool directory |

The workflow does not define these values. The runner service must load them
into its environment.

### Register the runner

Download and extract the GitHub Actions runner package into a new directory.
Get a registration token from the repository: Settings, Actions, Runners, New
self-hosted runner. The token is short-lived; do not commit it.

```sh
runner_dir="$HOME/actions-runner-grxcp"
# Download and extract the runner package into "$runner_dir" first.
cd "$runner_dir"
./config.sh --url https://github.com/kubeworkz/grxcp \
  --token <registration-token> \
  --name grxcp-wsl-runner \
  --labels grxgpu \
  --work _work \
  --unattended
```

`config.sh` adds the `self-hosted`, `Linux` and `X64` labels itself. Add only
the extra `grxgpu` label that the workflow selects. The runner name is local;
use another name on another host.

### Set VORTEX_PATH, GRXGPU and TOOLDIR

Write a `.env` file in the runner directory. The example uses the paths on the
current WSL host; replace them with the paths on your host.

```sh
cat > "$HOME/actions-runner-grxcp/.env" <<'EOF'
LANG=C.UTF-8
VORTEX_PATH=/home/kubew/g100-build-ff579080/build/install
GRXGPU=/home/kubew/g100-build-ff579080
TOOLDIR=/home/kubew/tools
EOF
chmod 600 "$HOME/actions-runner-grxcp/.env"
```

The service below loads this file. For a system unit, load the same file with
`EnvironmentFile=` in a drop-in unit.

### Run the runner service

The service below runs as the current user. Lingering lets the user service
start when WSL boots, without a login shell.

```sh
loginctl enable-linger "$USER"

mkdir -p "$HOME/.config/systemd/user"
cat > "$HOME/.config/systemd/user/actions.runner.kubeworkz-grxcp.grxcp-wsl-runner.service" <<'EOF'
[Unit]
Description=GitHub Actions Runner (kubeworkz-grxcp.grxcp-wsl-runner)
After=network-online.target
Wants=network-online.target

[Service]
ExecStart=%h/actions-runner-grxcp/runsvc.sh
WorkingDirectory=%h/actions-runner-grxcp
EnvironmentFile=%h/actions-runner-grxcp/.env
KillMode=process
KillSignal=SIGTERM
TimeoutStopSec=5min
Restart=on-failure
RestartSec=15

[Install]
WantedBy=default.target
EOF

systemctl --user daemon-reload
systemctl --user enable --now actions.runner.kubeworkz-grxcp.grxcp-wsl-runner.service
```

The unit uses the systemd `%h` specifier for the user's home directory. If the
runner directory is not the one shown above, change the three `%h` paths. For a
system service, use the runner's `svc.sh install` as root and add the same
`EnvironmentFile=` line in a drop-in unit.

### Check the runner

```sh
systemctl --user status actions.runner.kubeworkz-grxcp.grxcp-wsl-runner.service
```

On the repository's Settings, Actions, Runners page, `grxcp-wsl-runner` must
show as online and idle with the `self-hosted` and `grxgpu` labels. Then
dispatch the Showcase workflow from the Actions page. The job starts on the
runner instead of staying queued.

## What the checker does not prove

- It does not prove the record came from an unmodified tree: `build.dirty`
  reports the tree state. `publish.sh` refuses a dirty bundle by default, so
  the public branch does not carry one.
- It does not compare against another build. A record from another commit is
  checked statically or not at all; cycles are only comparable within one
  build, as the plan's S0 risk says.
- It does not prove the sample's own check is right, or that the sanitizer's
  reported line is the planted one; those are `tests/cuda_samples/` and the
  SANITIZE GATE's claims.
- A passing re-run on `simx` or `rtlsim` measures a model. It is not a claim
  about silicon.
