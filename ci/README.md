# `ci/` — continuous integration

Two tiers, and the distinction matters.

## Tier 1 — mock build (`ci/build_mock.sh`)

Runs on every commit. Compiles the runtime and tools against the mock driver in
`tests/mock/`, then runs the unit tests and `grx-smi`. No Vortex sysroot, no
simulator, no FPGA; a few seconds.

What it proves: the code compiles and links, the device record is internally
consistent, the error surface behaves, and the honesty flags are still set.

The **DOCS GATE** (`ci/check_docs.py`) runs first, because it needs nothing
built. It opens every `path/like/this` written in backticks in every markdown
file, resolves every inline markdown link relative to the page making it, and
checks that a reference like `cuda_mapping.md 7.13` names a section that
document actually has. It binds a bare `§7.13` to the document named before it
on the same line when exactly one is named and that mention is not only inside
a markdown link — inline, reference-style or image. It also binds a short
list of prose aliases — `CPU document`, `GPU document`, `PTA plan`,
`program plan`, `board plan`, scoped `plan` and `baseline`, and
`GRXCP architecture` — when
the alias is immediately before the section marker. A bare `architecture` is
not an alias, so a GPU-architecture reference cannot bind the core
architecture document. It checks each `#fragment` on those links against the
headings of its target page. It exists because a sweep done by hand found six
dangling references that several careful readings had not — a bench file
renamed out from under two documents, three GRXGPU paths written as if they
were ours, and a phase 6 exit clause quoting a Phase 4 target that was never
set. None were wrong when written. Reading does not catch this; only opening
the path does.

The gate also owns the six status entries in `docs/index.md` — heterogeneous
devices, PTA on the CPU, PTA on the GPU, the TPA-QCN review, the developer
interface, and ZLUDA. Each status is generated from the source document's
`Status:` header, limited to the clauses the index presents and with
parenthetical citations removed. The TPA-QCN review has no `Status:` line, so
its title supplies `a review`. The one editorial qualifier the header cannot
supply — `nothing built`, `not built`, or `one gate written and unrun` — is
declared explicitly in the registry. `--sync-index-status` regenerates the
index from the headers; the normal gate fails when it is stale. A small
evidence registry names the paths behind each status. Their existence is
checked; their sufficiency is not.

The gate also validates backticked `path:line` references when the path
resolves to a local file from the citing page or the repository root. It accepts
a single line, a `line:column` pair (the column is not checked), and a
`start-end` range, and fails when the file has no such line. A bare filename
that resolves nowhere is counted as unchecked, like the cross-repository paths.

Made mechanical, it immediately found two more. A ci/perf/baselines/\*.json tree
was listed in `grxcp_architecture.md` section 10 as one of five verification
gates, alongside three that exist — there is no ci/perf, there never was, and the
AGENTS.md section 4 rule about never hand-editing a baseline governs no
baselines. And `gpu_chip_design.md` §15 exposed a bug in the checker itself,
which demanded a dotted section number and so mistook a reference into another
repository for a section existing nowhere.

The hand sweep globbed thirteen markdown files; this reads every markdown file
in the tree, including the READMEs under `src/`, `tests/` and `tools/`. Fenced
blocks are deliberately not read — `grxcp_architecture.md` section 9 is an
intended-layout tree listing a dozen files nobody has written yet, and opening
those would report a plan as a defect. Measured: zero reference-shaped strings
currently live inside a fence, so that rule costs no coverage today.

What it does **not** prove: that every reference points at the *right* place.
A bare `section 7.10` binds to a document only when exactly one is named before
it on the same line and that mention is not only inside a markdown link. With
no eligible mention, the number must exist in some document here, not
necessarily the intended one. A filename inside an inline, reference-style or
image link is a citation, not the subject of the sentence, so it never binds
the number. Aliases are an explicit, source-scoped list; a phrase not in it
stays unbound rather than guessed. Anchors are checked against GitHub-style
heading slugs for same-page `#fragment` and `page.md#fragment` links; that
proves the heading exists, not that it still says what the link promised, and
duplicate-heading `-1` suffixes are not modelled. Bound disagreements fail the
gate. The six index statuses prove only that the status stem still comes from
the source header, that the index has not drifted, and that the listed evidence
paths exist. They do not prove the status is true, that the evidence is
sufficient, or that no unlisted capability exists; absence is not evidence. A
`path:line` check proves only that the file has that line, not that the line
still names the promised code; columns are parsed but not checked.
Paths into
other repositories — `grxgpu/...`, `c930/...`, fragments like `hw/dpi` —
cannot be resolved from this checkout and are counted and printed rather than
dropped, so if `tests/` were ever deleted its seventy-odd references would move
from checked to unchecked in plain sight instead of quietly passing.

Watched failing, on every run: `--self-test` builds a fixture tree with a
sound reference of each kind next to a broken one — a missing path, a
missing link, a bad cross-document anchor, a bad same-page anchor, a wrong
named section, a bare number bound to the wrong document, and a bare number
that exists nowhere. It fails unless every planted failure is caught and no
sound reference is reported. The fixture also cites `b.md` inside inline,
reference-style and image links — label, alt text and target — while the
bare `§7` exists only in another document. A filename inside a link must not
become the antecedent, or the self-test fails. Alias cases require a bound
alias and a missing aliased section, and require `GPU architecture §7` and
`c930 architecture document §7` to remain unbound while
`GRXCP architecture §9` binds. Status cases require all six generated values
to match, catch a stale index status, a changed source header, and missing
evidence, then sync the fixture index from its headers. Path:line cases cover a
local hit, an end-of-file miss, a missing local file, a bare local filename, a
line:column pair, a range, zero and reversed ranges, and the fenced/external
exclusions.

The **CROSS-DEVICE GATE** (`tests/unit/test_cross_device.cpp`) runs the runtime
against two devices on a machine that has one GPU. It is phase 7's device model,
and it needed the fixture rebuilt before it could exist at all.

`vx_device_open` returned the same `MockDevice` for every index, so
`GRXMOCK_DEVICE_COUNT=2` gave the runtime two device **slots** over one address
space and one memory pool. Every cross-device operation in CI passed for the
uninteresting reason that there was only ever one device — which is not the same
as those operations being correct. The mock now models N distinct devices, each
allocating from its own space, all starting at the same base, because that is
what per-device DDR means and because it is the case that makes an address
ambiguous.

That alone found two bugs, before any checking was written. `grxMalloc` on
device 1 returned **device 0's memory**: `take_best_fit` searched the whole free
list with no device filter, so device 1's allocation came out of device 0's slab
and was recorded as device 1's, while device 1's `grxMemGetInfo` still read zero
bytes in use. Fixing that produced the next bug on the next run, as predicted —
with device 1 allocating from its own slab both devices returned the **same
address**, and `g_live`, keyed by address alone, kept one of the two records.
The map is keyed by `(device, address)` now and the free list by
`(slab, address)`.

On top of that: a pointer live on another device and on no local allocation is
refused by `grxMemcpy`, `grxMemset` and `grxFree`. **The limit is stated rather
than hidden** — when an address is live on *both* devices nothing in a bare
`void*` says which was meant, so it is used as the current device's. Kernel
arguments are not covered: the launch path takes an opaque blob with no type
information, and a blob scan would be a heuristic, so it is written down in the
roadmap instead of shipped quietly.

Watched failing, four ways: the free-list device filter removed (device 1 stops
consuming device 1's memory), the `(device, address)` guard in the lookup
removed (all three refusals stop firing), the foreign-pointer refusal in memcpy
removed (two of them stop), and the module capability check removed. A fifth
ablation — resolving `grxFree`'s target by owner rather than by current device —
deadlocked, because `owner_device_of` takes the allocator lock; that hazard is
now written at its declaration.

The test carries its own positive control. Without it a runtime that refused
every pointer on every device would pass all four refusal assertions.

The order of the test's own steps is load-bearing and was wrong at first: device
0 has to allocate **before** device 1, or the free list is empty when device 1
asks and there is nothing to steal, and the first ablation passes. The
device-0-pointer-on-device-1 case has to run while device 1 owns **nothing**, or
the lookup stops at device 1's own entry and the second ablation passes. Both
were found by ablating, not by reading.

The **DISPATCH GATE** (`tests/unit/test_dispatch.cpp`) is phase 7's scope item
4 — "a documented, explicit rule for which engine a library call lands on. Not
automatic magic." The rule is that **the current device decides and nothing else
does**: no redirect, no fallback to another engine, a refusal instead. What was
missing was any way to observe it, and the decision was wrong.

The NPU check read `grxGetDeviceProperties(&prop, grxGetDevice(nullptr))`, and
`grxGetDevice` writes through its argument and **returns an error code** — with
`nullptr`, `grxErrorInvalidValue`, the value 1. So the routing consulted device
index 1 on every call and the current device on none of them. On a one-GPU
one-NPU machine, where the NPU is appended at index 1, that means an INT8
`GemmEx` issued while the current device was the **GPU** routed to the NPU: work
on silicon the caller did not select, with no error anywhere.

`grxblasGetGemmEngine` now reports the engine **and the device index the
decision was made about**, from the same function that makes it, so the answer
cannot drift from the behaviour. That index is the assertion, and it needs no
NPU: the gate runs with `GRXMOCK_DEVICE_COUNT=2` and checks that the reported
index follows `grxSetDevice`. With one device that is unobservable and the test
says so rather than passing quietly on the weaker configuration.

Watched failing two ways: restoring the `grxGetDevice(nullptr)` expression
("device 0: the decision was made about device 1"), and reporting a fixed 0
instead of the index decided about. There is a positive control — a well-formed
question must still be answered — so a build that refused every query would not
pass the three refusal cases.

A `grxblasSetPreferredDevice` was **declined**, and the reason is written in
`grxblas.h` next to the rule: a redirect is invisible at the call site, so the
same source line would run on different silicon depending on state set
elsewhere. Asking where work lands is the need; moving it silently is not.

Linking these tests taught the build system something too. `tests/CMakeLists.txt`
matched library dependencies by what a source **includes**, but only for
`tests/libs/`; a unit test that asks grxBLAS a host-side question linked nothing
and failed at the CMAKE GATE. The same include rule now covers `tests/unit/`,
and `ci/build_mock.sh` uses it as well.

The **ABI GATE** (`ci/check_abi.py`) compares `sizeof`, `_Alignof` and every
field's `offsetof` for the shared structs across four targets: x86-64 host,
riscv64 host, device rv64, device rv32. The kernel argument structs are
**written by the host and read by the device**, and a disagreement about one
offset is not an error anywhere — the kernel reads the blob where it was
compiled to and returns a wrong answer. `grxblas_sgemm_args` carries an
`abi_version` first field because that failure was anticipated; a version
catches a struct that *changed*, not two compilers that lay the same definition
out differently. Nothing had ever compared them, and until phase 7 the host was
x86-64 in every configuration anyone built.

Two of the four targets cannot run here — the device images are bare-metal
RISC-V for a core this container does not have — so each fact becomes an array
whose **length** is the number and `nm --print-size` reads it out of the object
file, executed or not.

The probe is **generated from the headers**, every field of every struct.
It was a hand-picked list first, and ablation killed that: planting a `size_t`
at the front of `grxdnn_gelu_args`, a struct the list covered by size only,
moved nothing the gate looked at. LP64 grew the struct by 8; ILP32 grew it by 4
then padded 4 to realign the `uint64_t` behind it, so both sizes moved by 8 and
stayed equal while every following field sat somewhere else on the device. Sizes
do not catch a layout change; offsets do, and a list of them written by hand is
one new field away from missing the field that breaks. A declaration the parser
cannot read is now a failure, not a silent omission.

Headers are annotated by **boundary**, and the annotation is checked. The first
run reported nine failures in `grx_abi.h`'s `grx_kernel_desc` — 40 bytes on LP64
and 32 on ILP32, because it holds a `const char*` and a `const
grx_kernel_param*`. Not a defect: **no device source includes that header.**
grxcc writes it and the runtime reads it, both compiled for the same host, so a
native pointer there is legitimate. Host-only headers are compared across the
hosts alone, and a device kernel that starts including one fails the gate — the
second ablation.

Where the discriminating power actually is, measured rather than assumed: the
two hosts are both LP64 and agree on every layout these headers can express. The
live edge is host against **device-rv32**. The riscv64 host leg earns its keep by
*executing* — alignment, argument passing, struct return — not by disagreeing
about offsets.

The **HOST MATRIX** now runs by default. `ci/build_mock.sh --host
riscv64-linux-gnu` has been able to cross-build and *run* the whole mock stack
under qemu-user since phase 4, behind a flag nobody's CI passed; "available" is
not "checked", and a leg nobody invokes reports nothing. The native leg takes 33
seconds and the riscv64 leg 15, measured, and the second runs every gate except
the two that say why they cannot. `GRXCP_NO_HOST_MATRIX=1` turns it off.

It proves there are no x86-isms and that structs survive a different ABI. It
proves **nothing** about a weak memory model, which qemu-user does not model,
and nothing about a GRX930 board.

The **NPU BACKEND GATE** drives `src/backends/npu_c930/` through four register
models — a bus with nothing on it, a bus that floats high, a live device, and a
device that accepts a launch and never finishes. The backend has no Vortex
dependency, so this needs no sysroot and no c930; register access goes through
injectable hooks precisely so those four states can be produced on a machine
that has none.

Two of them found bugs. `npu_c930_detect` read `STATUS` and accepted anything
that was not `0xFFFFFFFF` and not above `0x7` — its own comment said an absent
NPU reads `0x0`, and `0x0` passes that test, so any host where `/dev/mem` opens
grew an NPU it did not have. `npu_c930_gemm` waited for `!BUSY` with no `ERROR`
and never read the latched `DONE` bit, so a device that ignored every write
looked finished and the function reported success over a GEMM that never ran,
leaving `C` holding whatever it held before. Both fixed and both watched
failing: ablating the write-readback probe fails exactly the absent-bus case,
ablating the `DONE` check fails exactly the wedged case.

**A register model is not hardware.** A green run here says this backend's logic
is right. It says nothing about the c930, and must never be reported as the NPU
working — the same rule `tests/mock/` lives under.

The **PTA CHIPLET TWIN GATE** (`src/backends/pta_chiplet/test_pta_chiplet_twin.cc`)
holds the board plan's X5 twin to two things. To its map,
`docs/designs/pta_chiplet_regmap.md`: identity, the per-GEMM seed, 64-bit
counters, the completion contract behind a link, the calibration engine's words.
And to the vendored error model: every GEMM through the twin is `pta_gemm()`
called directly, bit for bit, and every calibration is `pta_cal_bank()`, on a
reference device the twin never sees. It also points this backend's own register
reader at the twin through a change of base, which is that map's claim that one
driver addresses a c930 tile and a chiplet. It needs a C and a C++ compiler and
nothing else, so it runs in tier 1 everywhere.

Then it builds five twins that are each wrong in one way, and has to fail
against each: `PTA_TWIN_ABLATE_SEED` runs every GEMM on `PTA_SEED` itself,
`PTA_TWIN_ABLATE_CAL_GUARD` takes a command into a calibrating tile,
`PTA_TWIN_ABLATE_RST_GUARD` honours a model reset under a running command,
`PTA_TWIN_ABLATE_ACT_ROUND` makes the activation stage's shift truncate, and
`PTA_TWIN_ABLATE_HELD_GUARD` lets a command run on operands an earlier network
left held.

**A twin is not a chiplet**, and there is no chiplet. A green run says the map
can be implemented as written and that this implementation is the model.

Under the same heading it runs the chiplet's **driver**,
`src/backends/pta_chiplet/pta_chiplet.cpp`, against that twin and against
windows and links that misbehave: a window with nothing behind it, a later
version of the map, a tile that never stops being busy, a link that will not
take a command and one that loses it. 54 checks: 27 on each of two builds, the
chiplet's working geometry, 128 × 64 (the board plan's B10, as revised on
2026-10-05), and the 256 × 64 it was first settled at, which was the only one
this gate ran until then, in 26. The driver's reader is held to this backend's
own, field for field, on the same device.

Then **the first board's queue**
(`src/backends/pta_chiplet/test_pta_chiplet_queue.cc`;
`docs/designs/pta_board_transport.md`). There the PTA is a module of its own on
the GRX930 host, and its work goes through a ring of descriptors in host memory
and a doorbell on its BAR's second page.
`src/backends/pta_chiplet/pta_chiplet_module.c` models that module, the queue
in front of the same twin, and the driver's `pta_chiplet_attach_queue` is the
host's half. The gate holds the module to the design with descriptors written
by hand — every way a command ends, the order its lines go out in, a halt, a
teardown and a reset — and the driver's transport through it to the twin's own
call, bit for bit. 110 checks, 55 on each of the two builds. Then five modules
each wrong in one way, from `PTA_MODULE_ABLATE_RECORD_FIRST` to
`PTA_MODULE_ABLATE_DOORBELL`, and the gate has to fail against each.

The **PTA CHIPLET DEVICE GATE** is the board plan's S4, in a CMake configuration
of its own: `-DGRXCP_ENABLE_PTA=ON` with the NPU flag off, so that neither
backend is found to depend on the other. It checks three things. That a build
with the backend and nothing attached enumerates **no** PTA device, because
there is no hardware path that could have found one. That the device the twin
becomes, through the seam in `pta_chiplet_testing.h`, reports what it is and
refuses everything that is not a GEMM (`tests/unit/test_pta_chiplet_device.cpp`,
44 checks a tile), including a GEMM when it has a window and no link. And that
`grxblasGemmEx` on it is the error model bit for bit, with the reference built
from `grxDeviceProp_t.analogGemm` alone
(`tests/libs/test_grxblas_pta_chiplet.cpp`, 49 checks over 4,164
results a tile). Neither test may skip in this configuration.

**Each runs twice, on two tiles**: 128 × 64, the chiplet's working geometry, and
256 × 64, which was the only tile either ran before 2026-10-05, in 44 and 48
checks. Enumeration happens once in a process, so one run is one tile, and the
tile is the gate's argument: `128x64`, which is also what no argument means, or
`256x64`. The script then reads the tile a run was on back out of its log, from
a line the gate prints off the device property, because a gate that ignored its
argument would run one tile twice and be reported as both.

Two things in those gates and the driver's follow a tile's rows, and each is
derived for the tile the run is on and not carried over from the other:

| | 128 × 64 | 256 × 64 |
|---|---|---|
| The ADC shift that puts a K tile of int8 products inside a 7-bit ADC, and a 6-bit one | 15, 16 | 16, 17 |
| K of the cases that walk two K tiles: a tile and 44 rows more, and a tile and 4 | 172, 132 | 300, 260 |

The results compared do not: 4,164 on each tile, because they follow a case's
outputs and not its K. The shifts are held by a `static_assert` beside the
function that derives them. The walk is held by a check that is new with the
second tile, the driver's 27th and the GEMM gate's 49th: it reads the tile's
own count of programmings and shots, so that a GEMM written to walk two tiles
each way is seen to have.

Nine planted errors were each watched failing one or both: the property losing
the GEMM's index, the property cached and not re-read, the operands reaching
the tile unswapped, a refused GEMM reported as success, a chiplet with no link
reporting success, `grxMalloc` not refused on the chiplet, the GEMM taking the
current device's pointers and not the parent's, the device reporting silicon,
and its profile claiming memcpy. Those nine were watched on 256 × 64, and were
not planted again when the second tile was added.

Four more were watched then, on both tiles. A twin whose GEMMs run on `PTA_SEED`
itself (`PTA_TWIN_ABLATE_SEED`) fails the GEMM gate and the driver's on each
tile. A K left at the larger tile's 300 fails the walk's check on 128 × 64 and
on nothing else. A gate made to build the working tile whatever it is asked
passes, and the script's reading of its log refuses the run. And a shift left
at the larger tile's 16 for both does not compile.

The **NPU GROUNDWORK** gate is phase 7 work that can be checked before there is
an NPU. `grxcp_architecture.md` section 6 fixes the c930 NPU's profile as
`GRX_CAP_GEMM` without `GRX_CAP_KERNEL_LAUNCH`, and fixes what a launch on it
must do: return `grxErrorNotSupported`, and **not** silently run the work on the
GPU. A fallback is the bad outcome precisely because it is not a wrong answer —
it is the right answer on the wrong engine, invisible until someone measures.

The runtime derives that capability from the device's own warp geometry rather
than from a device-type test, so the mock reaches the condition with
`GRXMOCK_NUM_WARPS=0` and no capability ID has to be invented for hardware that
does not exist yet. The gate runs the binary twice — once with zero warps, once
on the default device — because a refusal on its own would pass against a
runtime that refused every launch everywhere. Watched failing: with the
capability check removed, the zero-warp launch comes back as `launch exceeds a
per-core resource bound`, which describes a grid that does not fit rather than a
device that cannot run grids, and would send someone off to shrink their block
size.

It also runs the **CMAKE GATE**, which configures and builds the project through
its own `CMakeLists.txt` and checks that every library and tool the file claims
to produce exists. Everything else in tier 1 compiles GRXCP by hand, so nothing
had ever run the build system this project ships to its users — and it did not
work. The top level had `if(X) add_subdirectory(y) endif()` on one line, which
CMake rejects as a parse error rather than accepting as a terse spelling of the
same thing, and `src/CMakeLists.txt` and `cmake/grxrt.pc.in` did not exist at
all. That went unnoticed from the first commit until the GRX930 team asked
whether `cmake -DGRXCP_ENABLE_NPU=ON` builds.

That flag is checked here too, and it is checked for **building**: the NPU
backend exists in `src/backends/npu_c930/`, so both configurations are
configured and built, because "the GPU path is unchanged when the flag is off"
is a claim and not an assumption. The gate also asserts that the NPU test
targets were produced — `GRXCP_ENABLE_NPU` used to switch the source glob and
nothing else, so `npu_c930.cpp` went into `libgrxrt` while every
`#ifdef GRXCP_ENABLE_NPU` block in `context.cpp` compiled to nothing — and that
**no NPU is enumerated** on this machine, which has none. A build flag says what
code exists, not what hardware is attached.

What it does **not** prove: anything about hardware. The mock returns synthetic
capability values. A green tier-1 run says the runtime is not broken; it says
nothing about whether the device works.

```sh
./ci/build_mock.sh                 # finds vortex2.h from $VORTEX_PATH
./ci/build_mock.sh --vortex-include <dir containing vortex2.h>
```

## Tier 2 — real backends (`ci/run_real.sh`, `ci/testcases/grxcp.yaml`)

The declarative catalog, in the same shape as the GRX-G100 project's. Every
conformance case runs on **both** `simx` and `rtlsim`; a result that differs
between the two blocks the merge, because it is either a GRXCP bug or an
upstream model-parity bug and both matter.

Tier 2 needs an installed GRX-G100 sysroot. `ci/build_sysroot.sh` builds one
from a grxgpu checkout without needing the RISC-V toolchain or LLVM — the
driver and the SimX backend are plain C++. Add `--rtlsim` to also build the
Verilated RTL backend; that needs Verilator in the tool directory.

```sh
./ci/build_sysroot.sh --grxgpu ../grxgpu
export VORTEX_PATH=../grxgpu/build/install
./ci/run_real.sh
```

`ci/run_real.sh` compiles the runtime against the real driver, runs `grx-smi`,
runs the unit tests that do not need a device binary, and translates a CUDA
source with grxify then compiles, links and runs it. `$VORTEX_DRIVER` selects
the backend and defaults to `simx`.

`--list` prints the gates by name. `--only NAME` runs that gate and the gates
that leave the artifacts it reads, and skips every other one — a full run stops
at the first failure, which is right for a pass, but it makes each later gate
unreachable while the failure stands. On an rv32 sysroot the run stops at the
wide-tile gate, so:

```sh
./ci/run_real.sh --only phase4 --grxgpu ../grxgpu --tooldir $HOME/tools
```

runs the common setup, then the Phase 1 gate that leaves `.vxbin` — the Phase 4
attributes test loads that module — then the Phase 4 gate. The dependencies are
`gate_prereqs` in the script, and they cover only artifacts passed between
gates; the setup and the tool builds always run. A name that is not a gate is
an error that says so, not a run that does nothing.

The prerequisite is the section that builds the MODULE, not the one that builds
the object file. A library with no `.vxbin` does not fail: it prints "no device
kernels; skipping" and the gate passes having done nothing, which is how
`--only sgemm_crossover` once exited 0. For the same reason `--only perf` runs
the four bench sections that write `perf_block_rb.json`, `perf_gemm.json`,
`perf_gemv.json` and `perf_attn.json` before it compares them.

A prerequisite's own verdict still counts. `--only perf` runs the Phase 3 gate
for its `perf_gemm.json`, and that gate is red on rv32 for the documented
reason, so the run exits 1 after the perf comparison has printed. The deferred
verdicts are reported and re-raised even when `--only` skipped the report
section that used to carry them.

A gate whose section skips — no toolchain, no tensor unit, or `GRXCP_RUN_M2`
unset — ends with `gate NAME SKIPPED on simx`, not a pass. The skip message
itself is unchanged; only the final line stops claiming work that did not
happen.

**The Phase 0 exit gate is a tier-2 result**, and it passes on `simx` and on
`rtlsim`. `rtlsim` needs Verilator and the `hw/dpi` sources; build the sysroot
with `--rtlsim` to include it. The SHOWCASE GATE records on every backend the
sysroot can open.

`test_launch` runs in tier 1 only. It builds modules in the mock driver's own
image format, which the real loader has no reason to accept.

## Tier 3 — kernels

Running an actual kernel needs the device toolchain (VOLT plus the RISC-V
binutils), about 580 MB:

```sh
./ci/install_toolchain.sh --tooldir $HOME/tools --grxgpu ../grxgpu
# re-run the sysroot build with the toolchain visible: it then also builds the
# device-side CTA runtime (libvortex2.a) with the same CONFIGS as everything
# else. See "configuration provenance" below for why that matters.
./ci/build_sysroot.sh --grxgpu ../grxgpu --tooldir $HOME/tools \
  --configs "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE \
             -DVX_CFG_TCU_INT8_ENABLE"
./ci/run_real.sh --grxgpu ../grxgpu --tooldir $HOME/tools
```

`ci/build_kernel.sh` compiles a kernel into a `.vxbin` — what grxcc will do
internally in Phase 4. `tests/kernels/vecadd/` is the Phase 1 exit gate: a
kernel written against GRXCP's own device header, launched through
`grxLaunchFunction`, with the arithmetic checked on the host at sizes that
exercise the partial-warp path.

`tests/kernels/cycles/` is the calibration weight for device-cycle
measurement: it runs the same kernel at 1x, 2x and 4x the work and fails unless
the measured count follows. Nothing else in the tree may quote a cycle figure
without this passing — a measurement nobody has watched respond to its input is
not a measurement. `tests/bench/gemm_cycles.cpp` then reports what sgemm v0
costs, which is the baseline the tuned tensor-core kernel is gated against;
it is a report, and it fails only if the measurement itself is broken.

Event elapsed time is **not** a measurement of the device — the driver's
timestamps are host clocks, so on a simulator they measure the simulator. See
`include/grx/grx_cycles.h`.

`tests/kernels/dxa/` is the DMA gate: the host programs a tensor map, a kernel
stages a tile of a **padded** 2D array into shared memory through the engine,
and the host checks every element — in both the row-major and the transposing
destination layouts. Its tier-1 counterpart is `tests/unit/test_tensormap.cpp`,
which reads back the device-config-register writes the mock driver captured:
that half says the registers hold what they should, this half says the engine
does what the registers say.

`tests/kernels/ising/` is the Ising gate. The SIMT path uses one warp per
candidate to compute `F = J * S` and reduce the doubled energy with native
shuffles. The tensor path calls `grxblasGemmEx` with int8 inputs and int32
output for `F`, then a second kernel reduces `E2` with the same shuffle. Both
paths check every int32 field and int64 energy bit for bit against one exact
integer CPU reference. The gate also checks the field guard, the tensor
capability refusals, and the half-step quantization bound, and it runs
host-quantized inputs through both paths. The module links in slot 1 so it can
sit beside the grxBLAS image in slot 0. The gate runs on `simx` and `rtlsim`;
the tensor path
needs a sysroot built with `VX_CFG_TCU_INT8_ENABLE`, and the gate says so when
it skips that path.

`tests/graph/block_fusion.cpp` is the graph-ingestion and fusion prototype for
the transformer block. It builds a small tensor graph for the block, runs it
through existing grxBLAS and grxDNN primitives, and fuses three patterns:
per-head QKV bias adds become one batched launch, MLP bias plus GELU becomes
one launch, and causal mask plus softmax becomes one launch. The batched QKV
bias is grxDNN's shared-image `dnn_add_bias_batched`, called through
`grxdnnAddBiasBatchedForward`; the other two prototype kernels live in
`tests/graph/block_fusion_kernels.cpp` with their shared ABI in
`tests/graph/block_fusion_abi.h`, built in slot 1 beside the shared library
image in slot 0. The fused graph is checked against the unfused block bit for
bit at every observable stage and against the PyTorch reference in
`tests/libs/block_ref.bin` within the same tolerance as the phase 6 gate. Each
launch is probed with `grxCycleSlot` regions, and the gate reports launch
count, summed launch spans, and (when MCYCLE restarts per launch) launch
preamble for both graphs. The full three-case sweep and full-block cycle
measurement run on simx. On rtlsim the gate runs a bounded fusion micrograph
(one QKV-bias group, one bias+GELU pair, and one causal attention block) that
checks all three fused patterns bitwise against the unfused primitives and
measures their launch spans. A full 20-plus-launch block takes many minutes per
replay on RTL, so repeating the block twice sits outside the tier-2 budget.
MCYCLE is calibrated with four identical launches; the launch preamble is
reported only where MCYCLE restarts per launch (simx) and is `-1` on rtlsim,
where the counter is cumulative.

`tests/kernels/wmma/` is the tensor gate: one WMMA tile through
`grx::wmma`, compared **exactly** against a CPU reference. The host asks the
device for its tile shape rather than assuming one, and cross-checks the warp
width the kernel was compiled for against the width the runtime reports — a
disagreement there means the module and the runtime came from different
configurations, which is the failure "configuration provenance" below exists to
prevent. It skips when the device reports no tensor unit.

`tests/libs/test_grxblas_ex.cpp` covers `grxblasGemmEx` in all four transpose
combinations, including the ragged-`k` shapes. Those are the interesting ones:
transposing an operand moves `k` between the DXA descriptor's dimension 0 and
its outer dimension, and only the outer one is padded. TN puts `k` in
dimension 0 for both operands, so the kernel zeroes the staged tail itself
rather than inheriting a zero from whichever operand happened to be padded.
Watched in the failing direction — with the zeroing removed, exactly the TN
ragged-`k` cases fail and the other three stay correct.

`tests/libs/test_grxblas_l12.cpp` is the level-1/level-2 gate: saxpy, sscal and
sgemv, with every comparison EXACT. The values are small integers held in
floats, so every summation order gives the same bits and no tolerance is
available to hide a wrong answer behind — unlike the sgemm gate, which needs
one because the device accumulates in a different order. It has been watched
failing: reverting sgemv's transposed load to the classic wrong index makes all
five transposed cases fail and leaves the untransposed ones passing.

It said it covered negative increments and, for sgemv, it did not: every sgemv
case used `incx` of 1 or 2, and the one reversed vector was y. Five cases now
reverse x across both traversals, including one whose reduction is shorter than
a warp so that lanes with no element are exercised. Watched failing the same
way: a start offset that always begins at the near end takes exactly those five
red.

THE MODULE THE LIBRARY LOADS IS NOT THE ONE YOU JUST BUILT, unless you built
the right name. grxblas tries `grxlibs_kernels.vxbin` first, then
`grxblas_kernels.vxbin`, then `grxblas_sgemm.vxbin` (kModules in
`src/libs/grxblas/grxblas.cpp`). A rebuild of the second while the first is
present on disk changes nothing the test can see. This cost a wasted
sabotage — a kernel was deliberately broken and every case still passed —
which is the good outcome only because the sabotage was there to notice it.

`tests/bench/attention_cycles.cpp` splits attention into its four launches --
scores GEMM, causal mask, softmax, output GEMM -- over a sequence sweep, each
region summarised against its OWN clock with maxLive checked against occupancy.
It exists because block_cycles reports attention as one stage, which is what a
caller pays and not what a person tuning it needs: attention is the largest
stage and the only one whose share grows with sequence length, and there was
nothing to say which quarter of it to touch. Softmax was half, at every length.
It is still the largest single part after the fix, and that is what the checks
pin -- per sequence length, rather than as a trend, because the first version
compared the first share against the last and landed one rounding from red.

`tests/bench/gemv_cycles.cpp` prices sgemv on the device, both traversals, three
shapes each, and feeds the perf baseline gate. It exists because the hot-loop
census ranks kernels by instructions per float op, and an instruction count is a
prediction: it named sgemv the most expensive shipping kernel, and the cycles
are what say by how much. Every span is refused if `maxLive` exceeds device
occupancy, for the reason `block_cycles` refuses one — MCYCLE is not comparable
across launches (it restarts on simx and accumulates on rtlsim, 7.25), so a span
across two of them is a maximum over unrelated clocks.

`tests/libs/test_grxdnn.cpp` is the grxDNN gate: softmax and layer norm against
a host reference on five shapes — rows shorter than a warp, rows longer than
one, a padded leading dimension, in place, and the argument checks that must
refuse. Two cases carry numerical controls, and the controls are themselves
checked to discriminate: a row that overflows the naive `exp` before the max is
subtracted, and a row whose mean is large next to its spread, which the one-pass
`E[x²] − E[x]²` variance gets wrong. Watched failing for real — the first
`dev_rsqrt` was the `0x5f3759df` estimate with one Newton step and a comment
claiming 2e-6 relative error. It is 1.7e-3. Every layer-norm case failed and
every softmax case passed, which is the signature of the only thing the two do
not share.

The **GELU GATE** (`tests/libs/test_grxdnn_gelu.cpp`) is where the device's own
transcendentals become visible. The device build is `-nostdlib`, so grxDNN
carries its own `exp` and builds `erf` and `tanh` on top of it, and GELU is the
only op that uses them. The gate therefore **prints what it measures** rather
than only passing — the accuracy figures in `kernels/elementwise.cpp` are a
record of that measurement, swept over [-1000, 1000]:

    gelu, exact (erf) form    worst 5.36e-07 absolute, at x = 0.8158
    gelu, tanh form           worst 4.77e-07 absolute, at x = 4.0401

Those are larger than the erf polynomial's own quoted 1.5e-7, so `dev_exp` and
fp32 rounding contribute rather than the polynomial dominating — the sort of
thing only a measurement tells you, and the reason none of these numbers are
quoted from a table. This library has been wrong about exactly that before:
`dev_rsqrt` shipped claiming "about 2e-6 relative" for something that is 1.7e-3.

The two GELU forms are different functions, 4.73e-04 apart. The gate checks both
against PyTorch **and** checks that the device produces measurably different
answers for them — without which a run that passed both would mean the mode
argument was being ignored. Watched failing two ways: indexing the bias by row
instead of column (worst 3.76, and the row-invariance control fails too), and
swapping the two GELU modes (both form checks fail by exactly 4.73e-04). The
second leaves "the two forms differ" passing, which is correct — that check
catches a mode being *ignored*, not one being *inverted*, and neither check
covers the other.

The same gate checks the **batched bias** against a CPU reference and requires
every output bit to match. It is one float add per element, so there is no
accumulation order to excuse a tolerance. The cases cover the QKV head layout,
padded leading dimensions and batch gaps, in-place output, a broadcast bias,
and the probe capacity that the shared kernel's `grid.y` launch needs. The
batched kernel is in the shared image, so this is also the gate that proves the
prototype's batched QKV bias did not change when it moved there.

The **PHASE 6 EXIT GATE** (`tests/libs/test_grxdnn_block.cpp`) is the phase the
whole library was building toward: a complete pre-norm transformer block —
layer norm, QKV projection, causal attention, output projection, residual, layer
norm, MLP with GELU, residual — run end to end through GRXCP and compared to a
PyTorch block at **every one of its twelve stages**.

Every op in it is already gated on its own. What no single-op gate can see is
whether four correct ops *composed* are still correct: each fixes its own layout
convention and checks it in isolation, and composing them means a transposed or
mis-strided hand-off between two correct kernels, which produces plausible
numbers that nothing upstream would catch.

`tests/libs/block_ref.py` dumps every intermediate, not just the block's output,
and the gate compares them in order and **stops at the first disagreement** —
so a failure names the op rather than reporting that a ten-stage block is wrong
somewhere.

Watched failing two ways. Making the output projection overwrite per head
instead of accumulating leaves the H=1 case passing entirely — correctly, with
one head there is nothing to accumulate — and fails both H=2 cases at exactly
`p`, with every earlier stage green; that is a hand-off bug between two
individually-gated ops, which is what this gate exists for. Substituting the
exact GELU where the weights expect the tanh form fails at exactly `act` by
2.33e-04, and that ablation found a defect in the gate itself: the original
tolerance was three orders of magnitude looser than anything observed and let
the wrong activation through on two of three cases. It is now set from the
measurement.

**BLOCK CYCLES** (`tests/bench/block_cycles.cpp`) is a report rather than a
gate, except for its last section — which is a gate, and is the only reason the
rest is worth reading. The block runs at two sequence lengths and attention's
**share** must grow, because its scores matrix is seqLen squared while every
other stage is linear in seqLen. "The total went up" would be satisfied by
almost anything, including a counter that was really counting launches; that
differential would not.

Running it found that every grxDNN kernel constructed a `grx::cycle_probe` and
never called `finish()`. The slot was never written, the host summarised an
array of zeros, and nothing reported an error — the instrumentation had been
dead in every kernel since it was written, and only pointing it at a real
workload surfaced that, because nothing else had ever read a grxDNN slot. The
probe now finishes itself in its destructor and `finish()` is idempotent, so it
cannot be forgotten and grxBLAS's explicit calls still behave identically.

The first version of the bench also had every stage reporting zero because its
probe array was a `std::vector` — a host pointer the device cannot write. That
is now stated in `grxdnn.h` where the API is declared, since it produces a
silent record of nothing rather than an error.

What the report says, and it is not what intuition said: the GEMMs are **76%** of
the block in the four stages named as GEMMs — **80.3%** counting attention's own
two — GELU is **11.5%**, more than attention and both layer norms together
because the transcendental costs about 8.5× a bias add per element, and fusing
the bias into the GEMM epilogue, the obvious next optimisation, would save about
**2%**. See the roadmap's phase 6 progress note for the table.

The bench now also writes its raw spans with `--out`, and runs a second time
with `GRXBLAS_SGEMM_NAIVE=1`. That second run is the only bench execution added
for the baselines rather than reused, and it earns its minutes twice: it pins
the register-blocking speedup to a measured pair, and it is the control that
proves the kernel selection does anything at all.

The **SGEMM CROSSOVER GATE** (`tests/bench/sgemm_sweep.cpp`) is the sweep the
roadmap said was owed. Every shape is run through all three kernels — the
reference, the register-blocked one, and the 2D micro-tile — over the same
operands, plus batch, transpose, and a crossover bracket in steps of 8 outputs.

The rule it replaced — `k >= 16 || ceil(m/RM) >= warpSize` — was fitted to five
points from the block profile. Swept properly: **k never changes which kernel
wins** anywhere in the range (it moves the magnitude, 1.17× at k=4 against 1.53×
at k=32), and the coalescing boundary is not at m = 16 — m = 8 wins at n = 16.
What predicts the isolated GEMM is `m*n*batch >= 2 × resident threads`, which
explains every cell where the old rule is wrong on 8 of the m·k grid. Cells with
equal m·n agree to two decimals however m and n split, and batch scales it
exactly.

The threshold is `resident`, not `2 × resident`, because the **2×2 micro-tile**
moved it: at equal thread count that kernel beats register blocking
on **42 of 42** cells by 1.18× to 1.39×, so it stays ahead further down. The
crossover is bracketed in steps of 8 outputs — 0.88 at 48, 1.04 at 56, 1.17 at
64 — which is the diligence the rule before last lacked, its own crossover
having been bracketed by 8 and 16 with nothing swept between.

**There is no second threshold, and there was one for exactly one commit.** The
sweep runs the whole kernel family and the reason is legible in the disassembly
of the shipped image, counted per multiply-add in the inner loop:

| kernel | tile | loop ins | fp | loads | stack | ins/FMA | mem/FMA |
|---|---|---|---|---|---|---|---|
| `sgemm` | 1×1 | 24 | 1 | 2 | 0 | 24.00 | 2.00 |
| `sgemm_rb` | 4×1 | 53 | 4 | 5 | 0 | 13.25 | 1.25 |
| `sgemm_2d` | 2×2 | 14 | 4 | 4 | 0 | 3.50 | 1.00 |
| `sgemm_4x2` | 4×2 | 23 | 8 | 6 | 0 | 2.88 | 0.75 |
| `sgemm_4x4` | 4×4 | 35 | 16 | 8 | 0 | 2.19 | 0.50 |

The 4×2 tile used to beat the 2×2 one above `16 × resident` outputs, and the
rule had a threshold there. It was winning for a reason that had nothing to do
with its load count: the k loop indexed its operands as
`ta ? A[l + row*lda] : A[row + l*lda]`, and the compiler re-decided the
loop-invariant transpose every iteration. The 4×2 loop was **64** instructions
for 8 multiply-adds — 6 loads, 8 multiply-adds, 18 czero/or conditional selects
and 12 slli/srli index widenings. Half of it was address arithmetic, and a wider
tile won by spreading that over more outputs.

Walking pointers instead — the step is a constant decided once, before the loop
— cut that to 23, un-spilled the 4×4 kernel, and left the wider tiles with
nothing to amortise. Neither now earns its place: they approach the 2×2 tile
from below as the shape grows, best 1.02× and 0.96× over thirteen cells. So the
gate asserts the **negative**, which is worth pinning precisely because it could
come back — a change that makes the inner loop expensive again would show up
here as a wide tile winning, before it showed up anywhere else.

It asserts a **margin**, not a count, and it did not start that way. "Beats it on
no cell" is a strict inequality asked of a number sitting on 1.00 at the top of
the range, and it duly went red when an unrelated change to `dnn_layernorm`
relinked the image and moved the 9216-output cell from 0.99× to 1.02×. The bar
is 1.05×: above everything this has been watched to do on its own, and well
below the 1.07–1.21× margin that earned the second threshold when there was one.
The counts are still printed, so a wide tile drifting upward across several cells
is visible before it trips anything.

**On the rv32 sysroot this gate stops the run, and the width is the reason, not a
kernel.** The 1.05× bar and the loop counts in the table above come from the
64-bit image. The rv32 image is a different binary: the hot loop of
`sgemm_4x2` is 26 instructions and that of `sgemm_4x4` is 38, against 23 and 35,
and their frames are 112 and 160 bytes, against 192 and 288; the 2×2 loop is
unchanged at 14. `ci/perf/baselines/kernel_loops.json` is red at that width for
the same reason. Over three runs and two image layouts the wide tiles measure
**1.12×** (4×2 at 1024 outputs) and **1.06×** (4×4 at 80×80), so both margin
checks fail. The gate and the bar stay as they are: the wide tiles are staged
and the rule does not select them, so nothing that ships changes. Regenerating
the baselines at that width is a separate, reviewed step.

The gate asserts that no shape the rule blocks runs more than 1% slower than the
reference — in the m/k grid **and** in the n sweep, which is where the
crossover's k-sensitivity lives — that the rule never picks a safe kernel where
a faster one existed, that the 2×2 tile still beats the register-blocked one
everywhere, and that neither wide tile beats it anywhere. 113 seconds.

The **BLOCK SGEMM IN SITU** gate (`ci/sweep_block_sgemm.py`) asks the same
question where the GEMMs actually live. It flips **exactly one** of the block's
sgemm calls to a different kernel, runs the whole block again, and prices the
difference — once per call per alternative, at both sequence lengths, with
nothing else moving. On all 90 flips the rule picks the kernel that makes the
block faster. **375 seconds**; 92 runs of the block bench, and it is the gate
that decides what ships.

It was 405 seconds until the bench learned `--only-shape`. A flipped call
belongs to exactly one sequence length, so running the other one computed a
column of zeros: 73 runs of two shapes, where the 38 runs of one shape that
replaced them took about 95 seconds. It is also better isolation: each flip is
now priced against a baseline of its own configuration, so the untouched
shape cannot contribute anything at all.

Those gates are why tier 2 is long rather than the five minutes it took before
the kernel family grew: the block sweep alone now takes **375 seconds** of it.
That is a real cost and it is stated rather than hidden: five kernels measured
against each other in isolation and in place is what a tuning claim needs, and
the alternative — measuring a subset and inferring the rest — is exactly the
shortcut that produced the rule this one replaced.

Two details that are not incidental. Every flip is **confirmed against the
trace**: asking for a kernel is not the same as getting one, and a floor in the
decision, a module without that entry point and a misspelled variable all look
identical from outside — all three would show up as "this flip changed nothing",
which reads like evidence about the kernel and is evidence about the harness.
And only calls that **carried a probe** are priced. The block bench makes one
sgemm before any probe is attached — an availability check — and flipping *that*
moved the block total by 659 cycles, through nothing but the machine state it
left for the first stage. Warming both kernel paths first was tried and did not
work: the warm-up calls simply became the last thing before stage one. The
artifact is structural, so the sweep prices only what is measured, and the
library reports which calls those were.

A run is bounded at **120 seconds**. A flip that does not answer in that time
prints `failed: no answer in 120s, not priced`, is counted, and the sweep goes
on; the summary names it, and any timeout makes the final line `FAIL` even when
every priced flip passed. A timed-out **baseline** aborts the sweep instead,
because nothing can be priced without it. The bound is not a fix and is not
reported as one: a stalled run used to hold the whole sweep, and the stall is a
launch the device never finishes (`cuda_mapping.md` 7.48), not the price of a
row. A run that cannot finish now costs one row rather than the gate, and a
run that stops at the bound leaves a stall dump in the sweep's temporary
directory: the flip's line prints its path.

The dump behind that gap comes from `ci/stall_watchdog.c`: an `LD_PRELOAD` that
signals every thread of a run, records each stack and reads the command
processor's queue from the same process, then repeats the read a second later
so a stalled run can be told from a slow one. `ci/symbolize_stall_dump.py`
resolves the stacks against the maps the dump writes. Build and run lines are
in the file header.

That gate exists because this pair of questions was once answered differently
and the difference was believed. The isolated sweep said blocking wins at
attention's 8×8×8 batch-2 shape by 1.39×; the block profile said shipping that
cost 3766 cycles; the losing rule was kept, and `ci/README.md` said in this
paragraph that nobody knew why. **The block profile was wrong.** `VX_CSR_MCYCLE`
is not comparable across launches, attention is four launches sharing one probe
buffer, and its "cost" was a maximum over four unrelated clocks — visible, had
anyone looked, as 64 warps live at once on a device that holds 16. Measured per
launch, flipping those two calls *saves* 5990 cycles. See `include/grx/grx_cycles.h`
on `maxLive`, and the tier-1 gate `tests/unit/test_cycle_summary.cpp`.

`GRXBLAS_SGEMM_RB` and `GRXBLAS_SGEMM_NAIVE` exist for these two benches and
only for them: the rule refuses one kernel at shapes it dislikes, so measuring
whether the refusal was right needs a way to run it anyway. Both accept a list
of **call indices** — `#4,#5` — so one GEMM of a block can be moved while the
rest stay where they are; shape cannot express that, because at S = 8
attention's two GEMMs are both 8×8×8. `GRXBLAS_SGEMM_TRACE=<path>` writes what
the library actually did, one line per call, which is what the block bench could
not previously tell.

The **KERNEL LOOP GATE** (`ci/check_kernel_loops.py`) pins the shape of what
actually shipped: for each kernel in the device image, the innermost loop that
does the float work, and what that loop is made of.

It exists because every large finding in the tuning work was visible in this
disassembly first, and none of them was found by looking — each was found by
measuring a speedup, disbelieving it, and going to look:

| what was wrong | what the census showed |
|---|---|
| `sgemm` re-decided a loop-invariant transpose every iteration | 64 instructions for 8 multiply-adds, 18 of them conditional selects |
| `sgemm_4x4` spilled, so a better load count did not win | 7 stack accesses inside the k loop |
| `dnn_gelu` diverged on an elementwise kernel | 12 `vx_split` |
| `dnn_layernorm` re-tested two null pointers per element | 20 instructions for 3 float ops, now 15 |

One static property of the image would have shown all three. The gate compares
exact integers against `ci/perf/baselines/kernel_loops.json` — no tolerance, for
the same reason the cycle baselines have none: the disassembly of a
deterministic build is deterministic, and a moved number means the compiler
produced different code, which is worth a human look whichever way it went.

The stored census is the **rv64** image. The rv32 image is a different binary
and does not match it — see the width note under the SGEMM CROSSOVER GATE — so
regenerate this baseline only on an rv64 sysroot. The gate stays red on rv32.

What it **reports and does not gate** is which kernels still spill or diverge in
that loop. As of this writing that is one `vx_split` in each of the two tensor
kernels, in a loop with no float work in it. Those are named on every run so they
cannot go quiet, and they are not failures — a gate that turns red the day a
defect is *found* stops the suite being usable, and hiding it stops it being
honest. 2 seconds.

**The first census over-reported, and the correction is here because the number
was published.** With its original rule — "the loop with the most float
operations" — it named five kernels, `dnn_layernorm` worst at 7 stack accesses
and 4 `vx_split`. Those instructions exist, but they sit in the *row* loop, not
the element loop the report implied, and a per-row branch differs from a
per-element one by the row width. The rule is now **the innermost loop that does
float work** — innermost meaning it encloses no other backward branch — which is
also robust to a legitimate change splitting one loop into several siblings. It
was not: hoisting two loop-invariant null tests out of `dnn_layernorm`'s element
loop made the kernel 9% faster and made the old rule report more instructions,
more spills and more divergence, because it then picked the row loop enclosing
all four new siblings.

For a kernel whose work is not floating-point — `dnn_causal_mask` — it falls
back to the innermost loop of any kind, and the baseline records what it picked
rather than pretending the number means more.

The **PHASE 3 EXIT GATE** (`tests/bench/gemm_cycles.cpp`) is **red on purpose**,
and its failure is deferred to the end of the run so that the thirty sections
after it still execute.

It asserts that `grxblasGemmEx` costs at most a fifth of `sgemm` per output
element. That threshold was set when `sgemm` meant the one-thread-per-output
reference. The SIMT kernel has since been beaten three times — register blocking,
the 2×2 micro-tile, and hoisting the transpose decision out of the k loop — and
is now 3.76× faster at these shapes, so the ratio fell from 5.62× to **2.65×**
with the tensor path completely unchanged: 29.6 and 44.4 cycles per element in
both configurations. The bench measures `sgemm` a second time with the reference
forced and prints that ratio (9.96×) beside the gated one, so a reader can see
which side of the fraction moved.

The threshold was **not** adjusted to match. Moving it to 4× would read as a
relaxation forever; restating the gate against the reference kernel would freeze
its denominator and make it unfalsifiable by SIMT work. AGENTS.md section 4 does
not allow an assertion to be relaxed as a side effect of unrelated progress, and
this is exactly that side effect. What would make it pass is the tensor unit's
multi-CTA deadlock (`cuda_mapping.md` 7.12): three of five shapes are already
excluded here for tile starvation, which is a consequence of the single-CTA
workaround.

The **PERF BASELINE GATE** (`ci/check_perf.py`, `ci/perf/baselines/`) compares
270 gated metrics — 96 + 96 + 20 + 18 + 40 across the five baseline files —
against stored golden files. AGENTS.md section 4 had said since the first
commit that a moved number means real cycles moved, and
`grxcp_architecture.md` section 10 listed `ci/perf/baselines/` among five
verification gates — while no such directory existed and nothing compared any
number to anything. The benches printed and a human was expected to remember
last week's figure.

Tolerance is **zero**, and that is a measurement rather than a preference: three
consecutive runs of both benches were byte-identical, every stage and every
shape, and rebuilding `src/libs/kernels_all.cpp` produced a bit-identical
`.vxbin`. Only raw integers are stored — shares, cycles per element and speedups
are derived at compare time, because a stored `4.6%` drifts against its own
rounding and needs a tolerance to survive it while a stored `36749` does not.
The greatest number of warps live at once is stored beside each stage's span,
because that is what proves the span came from one launch: a stage that quietly
starts spanning two moves its cycles and its `maxLive` together, and pinning only
the cycles is how the last one went unnoticed for three commits.

Three things it refuses to do. It will not compare across a **different device
record or bench configuration** — a different core width, SM count or sgemm
variant is not a regression and not a pass, it is numbers about another machine,
or about this one built differently, so the comparison is refused and the gate
**fails**: a run that cannot be compared has verified nothing, and that outcome
is never reported as a moved cycle count. It will not report a
**renamed or reordered stage** as a regression; structure is part of the metric
key, so that is a separate verdict with a separate fix. And it will not run the
benches itself: the two steps above already wrote the files, so what is gated is
exactly what was printed.

It also gates one thing that has no baseline. `tests/bench/attn_gemm_tiles.cpp`
writes every sgemm tiling over attention's two shapes to perf_attn_tiles.json.
Those rows compare kernels rather than hold a level, so no golden is stored for
them. The relation is checked instead: no 4x2 or 4x4 tiling may beat the 2x2
tile at any swept sequence length and GEMM, every recorded row must agree with
the reference bit for bit, and a wide tile with no 2x2 row to compare against
fails rather than passing quietly. The document itself is required — a run that
does not write it fails the gate, because a claim that was not tested has not
been checked.

The 2x2 row is the interior kernel the rule selects at these shapes
(`sgemm_2d_i`); the general bounds-checked `sgemm_2d` is recorded separately as
`2d-g`, because it is not what ships when m and n are whole tiles.

It is one of two gates here that are **deferred rather than fatal**, the phase 3
gate being the other. Both exist because a red gate that hides the twenty
sections after it is worse than a red gate: a moved cycle count is recorded and
re-raised at the end, and everything else exits on the spot.

Watched failing, twice over. Planting a wasted 32-iteration loop in `dnn_gelu`
turned it red with gelu the largest mover at **+42.3%**, five times the next
entry — and moved all ten other stages too, between **−6.0%** and **+8.7%**,
with their source untouched, because the `.vxbin` relinks and every kernel's
addresses move with it. The planted build was itself reproducible run to run,
and reverting restored all 152 metrics the gate then had to exact, so that
spread is layout and not noise. The report therefore ranks movers by magnitude
and names the largest on its own line: when the image changed, rank is the
signal; when it did not, the exact value is. A band wide enough to absorb 8.7%
of layout would also swallow a genuine 8% regression, which is the worse trade.

Separately, `check_perf.py --self-test` runs in **tier 1**, where there is no
device: it checks that a different machine or configuration is not compared *and
fails the gate*, that one cycle of drift fails, that a renamed stage is a
structural change, that a declared tolerance is honoured *and announced*, and
that two configurations with identical cycles fail the naive/shipping
control. Five ablations turn it red, each run against a copy: dropping the
refusal, dropping the sentence that says the gate fails, accepting one cycle
of drift, calling a renamed stage a regression, and ignoring a declared
tolerance. That self-test was itself wrong once — it read the real baselines
directory, so the day real baselines appeared its missing-baseline case
stopped reaching the missing-baseline path.

Regenerating is `ci/check_perf.py --results build-real --regenerate`, and the
point of it is the diff: a moved number is meant to arrive in review beside the
code that moved it, never as a quiet edit to make a red gate green.

The **TEXTURE GATE** (`tests/kernels/texture/`) closes phase 6's coverage
clause, and what it gates is arithmetic and honesty — never hardware. The TEX
units are driven by the graphics path and unreachable from compute
(`cuda_mapping.md` 7.8, still open), so `grx::tex<>` addresses and filters in
SOFTWARE, in the calling warp. That is architecture section 10 rule 5's
sanctioned exception and nothing wider: an emulation reported through a device
property. **The flag is part of the gate** —
`grxDeviceProp_t.textureIsEmulated` must read 1, so a green run that quietly
stopped reporting the emulation fails. A phase gate closed by counting entry
points that pretended to be hardware would be the worst outcome available.

The reference is **PyTorch's `grid_sample`**, for the same reason the attention
gate uses PyTorch. A sampler is almost entirely convention — where a texel
centre sits, which way floor rounds a negative coordinate, what clamp means at
the far edge — and a reference written from the same reasoning as the
implementation agrees with it whether or not either is right. `align_corners
=False` is exactly CUDA's convention, and three of its padding modes are three
of our four address modes. WRAP has no equivalent and is checked against a
from-specification reference instead, labelled as the weaker check it is. 81
coordinates, inside and well outside on every side, against a field with
curvature: a linear ramp is the classic bad texture fixture, since bilinear
interpolation of a linear function is exact whatever weights you use.

Two things building it turned up.

`__builtin_floorf` **does not compile on a divergent value** for this device —
`error: unimplemented divergent codegen found!`. Measured across the family,
because which ones is the difference between a workaround and a superstition:
`floorf`, `ceilf`, `truncf`, `roundf` and `rintf` all fail; `nearbyintf`,
`fabsf` and `sqrtf` all compile. The five that fail lower to a float→int→float
sequence with an explicit rounding mode. No device code in the tree had ever
needed a rounding builtin, so this is the first thing that could have found it
(`cuda_mapping.md` 7.24).

And an **unexplained one, recorded as unexplained.** Written with a divergent
early return, the texel fetch produced wrong values in the border address mode
at 64 threads — three modes agreeing with PyTorch to 2e-7 and border out by
8.9e-1. The branch-free spelling, semantically identical, agrees everywhere. A
single-lane probe of the original is correct with every intermediate correct,
and **three minimal reproducers** — a bare divergent early return, one with a
bool out-parameter, one with the out-parameter set inside a switch — all run
correctly. No compiler defect was isolated and none is claimed; the repro that
did not reproduce was deleted rather than kept as a watch that always reports
FIXED. The workaround ships with that written at it.

The **ATTENTION GATE** (`tests/libs/test_grxdnn_attn.cpp`) is the last quarter
of the phase 6 exit gate, and the only gate here whose reference is a third
party's arithmetic. Attention is where grxDNN's row-major convention meets
grxBLAS's column-major one — twice, once transposed — so it is almost entirely
index bookkeeping, and a reference written from the same reasoning as the
implementation agrees with it whether or not either is right.

So the expected values come from `torch.nn.functional.scaled_dot_product_
attention` in float64. `tests/libs/attention_ref.py` generates them and checks
them in as `attention_ref.bin`, so this gate needs neither Python nor torch.
That script also simulates the exact `grxblasSgemm` calls the implementation
makes — leading dimensions, transpose flags, flat memory — and **refuses to
write the vectors** unless the simulation reproduces torch to 1e-12. The layout
algebra is settled on a laptop before a device sees it, which is why attention
passed on the device on the first run.

Watched failing three ways. Flipping `transa` fails everything but the 1×1 case,
caught by grxBLAS's own leading-dimension check before any arithmetic. Passing Q
and K in the order the formula reads — dimensionally valid, silently computes
scoresᵀ — fails every non-trivial case by 0.117 to 0.316; that is the mistake a
careful person makes, and nothing but an outside reference catches it. Removing
the causal mask fails **only** the two causal cases, so the mask does real work
and the five unmasked cases are not accidentally masked.

The 1×1×1×1 case is in the file to exercise the degenerate path, not the
algebra: every transpose of a 1×1 matrix is itself, so it passes under every
ablation above and proves nothing about layout on its own.

The **CROSS-LIBRARY GATE** (`tests/libs/test_libs_together.cpp`) is the one that
matters for the phase 6 exit gate, because that gate is a transformer layer and
a transformer layer is two libraries in one process. grxBLAS and grxDNN are
called interleaved — blas, dnn, blas, dnn — with the numbers checked on both
sides of the other library's call, and then grxBLAS's handle is destroyed while
grxDNN keeps using the module.

It runs **twice**. Once against the shared image, where it must pass; once
against a directory holding two separate per-library images and no combined one,
where it must fail *and* the log must contain `address range overlaps`. A
control that fails for some other reason is reported as a failure of the gate,
not as a pass. Both halves of the fix were watched failing: without
`kernels_all.cpp` the two images collide, and without the reference count in
`grxModuleUnload` exactly one case fails — the one where grxBLAS is destroyed
first, which is what a fix that unloads to make room would ship with.

`tests/kernels/cg/` is the cooperative-groups gate: `thread_block`,
`thread_block_tile` at two widths, `coalesced_group` taken inside a divergent
branch, the cluster, and `this_grid().sync()` through a cooperative launch, all
against references the host computes independently.

The grid barrier carries its own control, and it is the interesting part. Block
0 stalls before publishing, and the gate then runs the same kernel with the
barrier removed and requires it to get the answer WRONG. Without the stall both
blocks would publish long before either read, and the barrier test would pass
whether or not the barrier worked.

The **PROF GATE** runs `vecadd` under `grx-prof` at three sizes. Three of its
checks are about the trace being readable — it parses, the kernel slice carries
a device cycle count, and the report states which of its numbers are host-clock
— and the fourth is the one that matters: the device cycle count has to climb
with the work. A profiler emitting numbers nobody has watched respond to their
input is not measuring anything, which is the same reason `tests/kernels/cycles/`
exists. Tier 1 checks the other side: the mock driver refuses
`vx_device_mpm_query`, and no `device.*` argument may appear on any slice taken
against it. Absent, not zero. See `docs/designs/grx_prof.md`.

`tests/kernels/sanitize/` is the memory-checking gate. `build_kernel.sh
--sanitize` compiles it with AddressSanitizer's checks outlined into calls that
`src/device/grx_sanitize_rt.cpp` answers from the allocator's own map, and the
gate requires each of four planted bugs — an overflow, an underflow, a
use-after-free, a shared-memory overrun — to be reported *at the line it lives
on*. The line numbers are grepped out of the kernel source by marker comment,
so moving the code does not silently disarm the check.

It carries two controls, because a detector is only as trustworthy as its
negative case. The same kernel with the bug removed must come back clean, and
the same bug in an **uninstrumented** build must be reported as *unchecked*
rather than as clean — otherwise every build that forgot `--sanitize` would
pass this gate forever. See `docs/designs/grx_sanitize.md`.

The **stream-overlap WATCH** (`tests/repro/stream_overlap/`) answers a question
the roadmap gates all of phase 5 on: do two streams run at the same time? Two
kernels rendezvous through a device global, one per stream, waiter enqueued
first. Only a sighting **mid-spin** proves overlap — a sighting at iteration 0
means the setter finished before the waiter began, which is reordering, and a
first version that counted it as overlap reported overlap half the time on a
device that has none.

Its two controls DO gate, and that is the point: one checks the rendezvous works
at all, the other checks the detector can see a mid-spin sighting by having the
waiter set the flag itself halfway through. Without the second, "never saw it"
could equally mean the measurement is blind. The overlap answer itself is a
watch — exit 0 either way, read the message.

The **BARRIER GATE** (`tests/repro/barrier_duplication/`) is half gate and half
watch, because it covers a defect GRXCP works around rather than owns. Two
kernels do the same work behind a divergent branch: one calls GRXCP's
`__syncthreads()`, one calls upstream's bare `vx_barrier`. The first **must**
pass — it is the workaround, and a regression there is ours. The second is
expected to deadlock, and runs in a child under a timeout so CI reports the day
the toolchain stops duplicating it instead of hanging the run. `cuda_mapping.md`
section 7.20 has the disassembly and the attribute ablation.

The **PHASE 4 GATE** compiles `tests/grxcc/vecadd.grx.cpp` with `grxcc` and runs
it. One file, `__global__` kernels and `<<<>>>` launches in the same translation
unit, no module load and no `.vxbin` named anywhere. The sample checks computed
VALUES rather than return codes, because a mispacked argument blob produces a
wrong answer and not an error — a gate that only checked `grxSuccess` would pass
a driver that put every argument at offset zero.

`tests/grxcc/scopes.grx.cpp` covers the parser, which fails differently: a
mis-lexed file produces mangled generated source, usually with an error naming
something the author never wrote. It puts kernels at three scopes — file,
anonymous namespace, nested named namespace — and surrounds them with decoys: a
`__global__` in a comment, a `<<<` in a string and in a raw string, a namespace
alias. It too checks values, so a kernel that was parsed but never registered
cannot pass.

`tests/grxcc/attributes.grx.cpp` covers `__launch_bounds__` and the register
metadata, and both are checked against controls rather than against themselves.
A bounded kernel must REFUSE an oversized block *and* an otherwise identical
unbounded twin must ACCEPT the same launch — without the second half, a runtime
that refused every large launch would pass. A register-hungry kernel must report
MORE registers than a trivial one — without that, a driver returning any
constant would pass, which is exactly the failure the -1 sentinel existed to
prevent. Both ablations were run and both fail the gate. It also loads a
`.vxbin` nobody measured and requires -1 back, so "unmeasured" cannot quietly
become "zero"; that check runs FIRST, because only one module can be resident at
a time and touching the file's own kernels takes the slot.

Six controls follow, one per documented limit, because a limit that is written
down but not enforced is a bug with a paragraph attached. `grxcc` must REJECT a
launch of a name that is not a `__global__`, a templated kernel, a kernel that
is not at namespace scope, and two kernels sharing an unqualified name — the
last because the device entry point comes from the unqualified name, so they
would be one symbol on the device.

The rv32 argument guard is checked three ways. A kernel with a `long`
parameter, and one with a same-file alias of `long`, must each be refused *by
the diagnostic that names the parameter* — and, for the alias, the type it
resolves to, or the author is told to fix a parameter that already reads as
`int`. Neither may leave a binary behind. At rv64 both files must compile,
since a `long` is the host's width there and refusing it would be the bug.
These are the only controls that build the device half: the guard compares
against the width of the image it just linked, so `--emit-only` never reaches
them.

The sixth is the opposite failure, a refusal of working code. `Foo::T` is a
member type, and a file-scope alias named `T` is a different type; a kernel
taking `Foo::T` must build AND compute beside that alias, and the gate reads
the value back rather than trusting the exit code.

The **HOST MATRIX GATE** compiles a grxcc program's host pass for
`riscv64-linux-gnu`, because GRX-G100 hangs off a GRX930 and that is a RISC-V
SoC. It compiles and does not link: the driver in the container is x86_64, so a
riscv64 object has nothing to link against. The stronger claim about the runtime
belongs to `ci/build_mock.sh --host riscv64-linux-gnu`, which cross-builds the
whole mock stack and RUNS it under qemu-user — a planted
`__builtin_ia32_rdtsc` was watched passing the native build and failing that one.

The **CUDA SAMPLES GATE** builds and runs `tests/cuda_samples/`: eleven CUDA
programs whose only concession to GRXCP is including `grx_cuda_compat.h`. It is
the phase 4 exit gate's second claim, and its value is entirely in what the
first pass found — eleven failures out of eleven, listed in that directory's
README. The eleventh sample, `11_histogram_atomics.cu`, is checked the other way
round: on a build with no A extension it must REFUSE to compile with a message
naming the reason, because the alternative is an AMO the simulator aborts on
silently. On a build with the extension it is expected to compile and run, and
the gate reads the device's own capability bits to decide which it is.

Without a toolchain, `run_real.sh` **skips** that gate and says so, rather than
reporting a pass over work that never ran. The grxBLAS gate behaves the same
way: no kernels built means it exits 77 (skip), because "nobody compiled it"
must not read as "the GEMM is broken".

The **SHOWCASE GATE** records every item in `tools/showcase/workload.json` on
each backend the sysroot can open, builds a bundle with a `manifest.json` of
digests, and validates it. It requires every sample to pass, re-runs one sample
to prove the recorder reproduces its own record, and plants a wrong cycle count
in a copy of the bundle to prove validation fails. A backend the sysroot cannot
open is skipped by name. `tools/showcase/publish.sh` publishes a validated
bundle to the `showcase` branch; a bundle that does not validate is never
published, and a bundle whose manifest says the tree was dirty is refused
unless `--allow-dirty` is given.

## Configuration provenance

A GRX-G100 sysroot is built for a *particular machine*. `VX_config.toml` is the
small FPGA baseline — no tensor unit, no DMA engine — and a real configuration
is a `CONFIGS` override on top of it:

```sh
./ci/build_sysroot.sh --grxgpu ../grxgpu --tooldir $HOME/tools \
  --configs "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE \
             -DVX_CFG_TCU_INT8_ENABLE"
```

`VX_CFG_TCU_INT8_ENABLE` is in that list because the tensor unit's input types
are a build-time choice and int8 is off by default: without it
`grxblasGetTensorTypes` reports fp16 alone and there is nothing to gate an int8
GEMM against. `VX_CFG_TCU_WGMMA_ENABLE` is deliberately **not** in it — turning
it on was tried, it does not fix the multi-CTA deadlock
(`docs/designs/cuda_mapping.md` 7.12), and enabling a feature nothing exercises
only widens the gap between what the sysroot claims and what has been run.

Here is the trap, and it is a quiet one. The installed sysroot records nothing
about how it was configured: there is no generated config header in the install
tree, and `vortex-kernel.pc`'s `Cflags` carry only an include path. So anything
compiling device code afterwards falls back to the repo's baseline toml. The
result is a runtime that reports `tensor` in its capability list and a kernel
compiled as though the tensor unit does not exist — and a tensor test that
passes having tested nothing.

Three things keep that from happening:

1. `ci/build_sysroot.sh` writes the `CONFIGS` string it used to
   `$VORTEX_PATH/share/grxcp/device_configs`, and builds `libvortex2.a` with
   the same string when a toolchain is available.
2. `ci/build_kernel.sh` reads that file, feeds it to `gen_config.py`, and
   **prints** the resolved feature bits before compiling. `--configs`
   overrides; a sysroot with no record produces a warning, not silence.
3. `grx_wmma.h` and `grx_pipeline.h` refuse to compile when the configuration
   they are being built for lacks the unit they exist to drive. That backstop
   is deliberately at the header, so it holds no matter how the kernel is
   built.

The right long-term fix belongs upstream: the sysroot should describe its own
configuration, ideally through `vortex-kernel.pc`. Item 1 is shaped so that
switching to an upstream mechanism is a one-line change.

### The configuration this project builds against

```
./ci/build_sysroot.sh --grxgpu <path> --tooldir <path> \
  --configs "-DVX_CFG_EXT_TCU_ENABLE -DVX_CFG_EXT_DXA_ENABLE \
             -DVX_CFG_TCU_INT8_ENABLE -DVX_CFG_NUM_WARPS=16"
```

`VX_CFG_NUM_WARPS=16` is the one that is not about a hardware unit, and it is
here because of `tests/cuda_samples/`. The toml default of 4 warps over a 4-lane
warp gives `maxThreadsPerBlock` **16**, and five of the CUDA samples hard-code a
32-thread block — as CUDA programs do, because no CUDA device has ever had a
maximum block that small. Sixteen warps gives 64, and the samples run.

It is worth knowing that widening the core moved two gates, because both moves
were the device being more truthful rather than anything getting worse: the prof
gate's cycles-ratio band was calibrated to a narrow core and is now a marginal
cost, and the phase 3 GEMM gate exposed that the tensor path's parallelism is
bounded by its output tile count. `docs/designs/grxcp_roadmap.md`'s phase 4
progress note has both.
