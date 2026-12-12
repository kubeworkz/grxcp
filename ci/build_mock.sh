#!/usr/bin/env bash
# Build and smoke-test GRXCP against the mock driver -- no Vortex sysroot, no
# simulator, no FPGA. This is what CI runs on every commit so a broken runtime
# is caught in seconds rather than in a simulator run.
#
# It proves the code compiles, links, and reports a self-consistent device
# record. It proves NOTHING about real hardware: the Phase 0 exit gate is
# grx-smi on simx and rtlsim, which needs the real sysroot (see ci/README.md).
#
#   ./ci/build_mock.sh [--vortex-include <dir>]
#
# The mock still needs the real vortex2.h so it implements the actual driver
# ABI rather than a paraphrase of it. Point --vortex-include at the GRX-G100
# installed sysroot's include directory, or set VORTEX_PATH.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build-mock"

VORTEX_INCLUDE=""
VORTEX_CFLAGS=""
HOST_TRIPLE=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    --vortex-include) VORTEX_INCLUDE="$2"; shift 2 ;;
    --host)           HOST_TRIPLE="$2"; shift 2 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

# The strict mode exists so a missing host leg cannot pass quietly, so its own
# opt-out must not be able to win.
if [[ -z "$HOST_TRIPLE" && "${GRXCP_REQUIRE_HOST_MATRIX:-0}" == "1" \
      && "${GRXCP_NO_HOST_MATRIX:-0}" == "1" ]]; then
  echo "error: GRXCP_NO_HOST_MATRIX=1 skips the matrix that" >&2
  echo "       GRXCP_REQUIRE_HOST_MATRIX=1 requires. Set only one." >&2
  exit 1
fi

# Ask pkg-config before guessing at directory layouts: the installed sysroot
# does not put its headers where an --prefix=/usr/local intuition expects
# (they land in $VORTEX_PATH/runtime/include), and a script that hardcodes one
# layout fails with "not found" while the header is sitting right there.
if [[ -z "$VORTEX_INCLUDE" && -n "${VORTEX_PATH:-}" ]]; then
  if PKG_CONFIG_PATH="$VORTEX_PATH/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
     pkg-config --exists vortex-runtime 2>/dev/null; then
    # Take EVERY include directory pkg-config names, not just the one holding
    # vortex2.h: the runtime also includes VX_types.h, which the sysroot keeps
    # in the kernel include directory. Picking one directory compiles most of
    # the runtime and then fails on whichever file needs the other.
    VORTEX_CFLAGS="$(PKG_CONFIG_PATH="$VORTEX_PATH/lib/pkgconfig:${PKG_CONFIG_PATH:-}" \
                     pkg-config --cflags-only-I vortex-runtime)"
    for flag in $VORTEX_CFLAGS; do
      [[ -f "${flag#-I}/vortex2.h" ]] && { VORTEX_INCLUDE="${flag#-I}"; break; }
    done
  fi
  for d in "$VORTEX_PATH/runtime/include" "$VORTEX_PATH/include"; do
    [[ -n "$VORTEX_INCLUDE" ]] && break
    [[ -f "$d/vortex2.h" ]] && VORTEX_INCLUDE="$d"
  done
fi

if [[ -z "$VORTEX_INCLUDE" || ! -f "$VORTEX_INCLUDE/vortex2.h" ]]; then
  echo "error: vortex2.h not found${VORTEX_PATH:+ under $VORTEX_PATH}." >&2
  echo "  Set VORTEX_PATH to the installed GRX-G100 sysroot, or pass" >&2
  echo "  --vortex-include <dir containing vortex2.h>." >&2
  exit 1
fi

# --- host target ------------------------------------------------------------
#
# GRXCP's host half has to run on the machine the GPU is attached to, and for
# the GRX930 that machine is a RISC-V64 SoC rather than an x86 box. A runtime
# that has only ever been compiled for x86_64 is a runtime nobody has checked
# for x86-isms, so this script can build and RUN the whole mock stack for
# another host through a cross compiler and an emulator.
#
#   ./ci/build_mock.sh --host riscv64-linux-gnu
#
# Running matters more than compiling. A cross compile catches inline asm and
# __x86_64__ ifdefs; only an execution catches a struct laid out differently, a
# signed char assumption, or an alignment fault. qemu-user runs the result
# straight from this container.
RUN=()
if [[ -n "$HOST_TRIPLE" ]]; then
  CXX="$HOST_TRIPLE-g++"
  BUILD="$ROOT/build-mock-${HOST_TRIPLE%%-*}"
  if ! command -v "$CXX" >/dev/null 2>&1; then
    echo "SKIPPED: no $CXX. Install it (Debian/Ubuntu: g++-$HOST_TRIPLE) to"
    echo "         check that the runtime is not x86-specific."
    # Tier 1 installs the compiler and the emulator, so a skip there would
    # mean the leg never ran.
    if [[ "${GRXCP_REQUIRE_HOST_MATRIX:-0}" == "1" ]]; then
      echo "FAILED: the host matrix is required and cannot run."
      exit 1
    fi
    exit 0
  fi
  # Native builds need no emulator; anything else does, and saying so beats
  # producing binaries nobody ran.
  if [[ "$HOST_TRIPLE" != "$(uname -m)"* ]]; then
    emu="qemu-${HOST_TRIPLE%%-*}-static"
    if ! command -v "$emu" >/dev/null 2>&1; then
      echo "SKIPPED: $CXX is present but $emu is not, so the result could be"
      echo "         built and not run. Install qemu-user-static."
      if [[ "${GRXCP_REQUIRE_HOST_MATRIX:-0}" == "1" ]]; then
        echo "FAILED: the host matrix is required and cannot run."
        exit 1
      fi
      exit 0
    fi
    RUN=("$emu" -L "/usr/$HOST_TRIPLE")
  fi
  echo "==> host target: $HOST_TRIPLE  (CXX=$CXX${RUN:+, run under ${RUN[0]}})"
fi

CXX="${CXX:-g++}"
CXXFLAGS="-std=c++17 -Wall -Wextra -O1 -g -I$ROOT/include -I$VORTEX_INCLUDE $VORTEX_CFLAGS"

mkdir -p "$BUILD"

# First, because it needs nothing built and a docs-only change deserves a
# verdict in a second rather than after a full compile. A hand sweep found six
# dangling references that several readings had not; this is that sweep, made
# mechanical, over every markdown file in the tree rather than the thirteen the
# hand version happened to glob. It self-tests before it reports.
echo "==> DOCS GATE: every documented path, link and section reference resolves"
python3 "$ROOT/ci/check_docs.py"

# Only the comparator's LOGIC, which needs no device: that it refuses a
# different machine or bench configuration rather than comparing it, that both
# refusals report the gate as failed, that it fails on one cycle of drift, that
# it calls a renamed stage a structural change rather than a regression, and
# that it announces any tolerance it honours. The numbers themselves are gated
# in tier 2, which is the only tier that can produce them.
echo
echo "==> PERF COMPARATOR: the baseline checker's own logic, without a device"
python3 "$ROOT/ci/check_perf.py" --self-test

echo
echo "==> IN-SITU SWEEP SCORING: the block sgemm gate's logic, without a device"
# ci/sweep_block_sgemm.py needs a device to measure anything, but the part that
# decides whether a flip HELPED is arithmetic, and arithmetic that only ever
# runs on the one machine with a simulator is arithmetic nobody has watched
# fail. The self-test plants a flip that helps, one that hurts, one that moves
# nothing, and a pair to rank -- including the case that would be hidden by
# summing across shapes instead of scoring the shape the call belongs to.
python3 "$ROOT/ci/sweep_block_sgemm.py" --self-test

echo
echo "==> KERNEL LOOP CENSUS: the checker's own logic, without a toolchain"
# ci/check_kernel_loops.py reads the disassembly of the shipped kernel image, so
# it needs a device toolchain and runs in tier 2. What it DECIDES -- which loop
# is the hot one, what counts as float work, whether a field moved -- is
# arithmetic over text, and arithmetic that only ever runs on the one machine
# with a toolchain is arithmetic nobody has watched fail. The self-test feeds it
# a planted disassembly with a known spill and a known divergence.
python3 "$ROOT/ci/check_kernel_loops.py" --self-test

echo
echo "==> PTX CENSUS: the offline census's own logic, without a GPU or toolkit"
# tools/ptx_census.py reads fatbins, PTX, SASS dumps and trace logs, so it
# needs no device. Its self-test builds a fatbin, an ELF and a SASS dump,
# decodes a fixed zstd frame, and checks the module and launch counts from a
# fixed trace log.
python3 "$ROOT/tools/ptx_census.py" --self-test

# The strict host matrix must fail on a missing cross compiler, and must not be
# turned off by the opt-out. Only the native leg runs this, because the test
# re-enters this script with --host.
if [[ -z "$HOST_TRIPLE" ]]; then
  echo
  echo "==> HOST MATRIX STRICT MODE: a missing cross compiler is a failure"
  bash "$ROOT/ci/test_require_host_matrix.sh"
fi

# Also before the build, and it compiles for four targets of its own. The kernel
# argument structs are WRITTEN by the host and READ by the device; a disagreement
# about one offset is not an error anywhere, the kernel just reads the blob where
# it was compiled to and returns a wrong answer. Nothing had ever compared them,
# and phase 7 makes the host RV64 for the first time.
#
# Skipped on a cross build: the checker invokes the cross and device compilers
# itself, so running it from inside the riscv64 leg would repeat the identical
# comparison.
if [[ -z "$HOST_TRIPLE" ]]; then
  echo
  echo "==> ABI GATE: one layout for the shared structs, on every target"
  python3 "$ROOT/ci/check_abi.py" --tooldir "${GRXCP_TOOLDIR:-/home/claude/tools}"
fi

echo
echo "==> compiling runtime"
RT_OBJS=()
for src in "$ROOT"/src/runtime/*.cpp; do
  obj="$BUILD/$(basename "${src%.cpp}").o"
  $CXX $CXXFLAGS -c "$src" -o "$obj"
  RT_OBJS+=("$obj")
done

echo "==> compiling mock driver (test fixture, never installed)"
$CXX $CXXFLAGS -c "$ROOT/tests/mock/vortex_mock.cpp" -o "$BUILD/vortex_mock.o"
RT_OBJS+=("$BUILD/vortex_mock.o")

echo "==> linking tools"
for tool in grx-smi grx-conform; do
  $CXX $CXXFLAGS -c "$ROOT/tools/$tool/main.cpp" -o "$BUILD/$tool.o"
  $CXX "${RT_OBJS[@]}" "$BUILD/$tool.o" -o "$BUILD/$tool"
done
# grxify links nothing from the runtime on purpose: a source translator must
# work on a machine with no device stack installed.
$CXX $CXXFLAGS -c "$ROOT/tools/grxify/main.cpp" -o "$BUILD/grxify.o"
$CXX "$BUILD/grxify.o" -o "$BUILD/grxify"

# grxBLAS's HOST half, for the unit tests that ask it questions. Its kernels
# are device-side and are a tier-2 concern; the dispatch rule is not, and the
# routing bug this exists to catch was pure host code.
$CXX $CXXFLAGS -I"$ROOT/src/libs/grxblas" \
  -c "$ROOT/src/libs/grxblas/grxblas.cpp" -o "$BUILD/grxblas_host.o"

echo "==> linking unit tests"
TESTS=()
for src in "$ROOT"/tests/unit/*.cpp; do
  name="$(basename "${src%.cpp}")"
  $CXX $CXXFLAGS -I"$ROOT/tests/unit" -c "$src" -o "$BUILD/$name.o"
  # Linked by what the test INCLUDES, not by its name -- the same rule
  # tests/CMakeLists.txt uses, and for the same reason: a filename convention
  # is one rename away from silently not building a test.
  extra=()
  grep -q '#include <grx/grxblas.h>' "$src" && extra+=("$BUILD/grxblas_host.o")
  $CXX "${RT_OBJS[@]}" "${extra[@]+"${extra[@]}"}" "$BUILD/$name.o" -o "$BUILD/$name"
  TESTS+=("$name")
done

echo
echo "==> unit tests (default config)"
for t in "${TESTS[@]}"; do
  printf -- "--- %s\n" "$t"
  # `if`, not a bare call: `set -e` would take the script down on the skip
  # before the exit code could be looked at.
  if "${RUN[@]}" "$BUILD/$t"; then rc=0; else rc=$?; fi
  # 77 means the test said which configuration it needs and this run is not it.
  # A skip is not a pass and is printed as itself; test_cross_device needs two
  # devices and gets them in the CROSS-DEVICE GATE below.
  [[ $rc -eq 0 || $rc -eq 77 ]] || { echo "FAILED: $t"; exit 1; }
done

echo
echo "==> unit tests (FPGA backend: managed memory must be gated off)"
for t in "${TESTS[@]}"; do
  if VORTEX_DRIVER=xrt "${RUN[@]}" "$BUILD/$t" > /dev/null; then rc=0; else rc=$?; fi
  # 77 is the skip convention: a test that needs a configuration this run does
  # not have says so and is not a failure. test_cross_device needs two devices.
  [[ $rc -eq 0 || $rc -eq 77 ]] || { echo "FAILED on xrt: $t"; exit 1; }
done
echo "all tests pass on the FPGA backend selection too"

echo
echo "==> CROSS-DEVICE GATE: two devices, and the pointers that cross between"
# Phase 7's device model, checked on a machine with one GPU.
#
# It needed the mock to model N DISTINCT devices first. vx_device_open handed
# out the same MockDevice for every index, so GRXMOCK_DEVICE_COUNT=2 gave the
# runtime two device slots over one address space and one memory pool: every
# cross-device operation passed because there was only ever one device.
#
# Making them distinct found, before a line of checking was written, that
# grxMalloc on device 1 returned DEVICE 0's MEMORY -- take_best_fit searched
# the whole free list with no device filter. Fixing that produced the next bug
# on the next run, as predicted: both devices then returned the SAME address
# and g_live, keyed by address alone, kept one of the two records.
#
# Run with the count set, because the default is one device and this proves
# nothing there. The test carries its own positive control: the same pointer
# that is refused on the wrong device must be accepted on the right one, or a
# runtime that refused everything would pass.
GRXMOCK_DEVICE_COUNT=2 "${RUN[@]}" "$BUILD/test_cross_device"

echo
echo "==> DISPATCH GATE: which engine a grxBLAS call lands on, and whose device"
# Phase 7 scope item 4: "a documented, explicit rule for which engine a library
# call lands on. Not automatic magic."
#
# The rule is that the CURRENT DEVICE decides and nothing else does. What was
# missing was any way to observe it -- and the decision was wrong. The NPU check
# read grxGetDeviceProperties(&prop, grxGetDevice(nullptr)), and grxGetDevice
# RETURNS AN ERROR CODE, so it consulted device index 1 on every call and the
# current device on none. On a one-GPU-one-NPU machine that means an INT8
# GemmEx issued on the GPU routed to the NPU: work on silicon the caller did
# not select, with no error.
#
# Run with two devices, because with one the index cannot be seen to FOLLOW
# grxSetDevice, which is the whole assertion. The test says so itself rather
# than passing quietly on the weaker configuration.
GRXMOCK_DEVICE_COUNT=2 "${RUN[@]}" "$BUILD/test_dispatch"

# And the single-device machine must still be a single-device machine.
[[ "$("${RUN[@]}" "$BUILD/grx-smi" 2>/dev/null | grep -c 'device 1')" == "0" ]] || {
  echo "  FAIL  a second device is enumerated without GRXMOCK_DEVICE_COUNT"; exit 1; }
echo "  ok    and one device is still one device without the override"

echo
echo "==> API table / compat header drift check"
python3 "$ROOT/ci/check_compat_table.py"

echo
echo "==> conformance report"
"${RUN[@]}" "$BUILD/grx-conform"

echo
echo "==> end-to-end: translate a CUDA source, compile it, link it, run it"
"${RUN[@]}" "$BUILD/grxify" --check "$ROOT/tests/conformance/portable_port.cu"
"${RUN[@]}" "$BUILD/grxify" "$ROOT/tests/conformance/portable_port.cu" \
  -o "$BUILD/portable_port.grx.cpp" 2>/dev/null
$CXX $CXXFLAGS -c "$BUILD/portable_port.grx.cpp" -o "$BUILD/portable_port.o"
$CXX "${RT_OBJS[@]}" "$BUILD/portable_port.o" -o "$BUILD/portable_port"
"${RUN[@]}" "$BUILD/portable_port"

echo
echo "==> grx-prof against the mock: no counters, and no invented ones"
if [[ ${#RUN[@]} -gt 0 ]]; then
  echo "SKIPPED on a cross host: grx-prof runs its subject in a CHILD process,"
  echo "        and qemu-user does not emulate a binary it did not start."
  echo "        The counter-unavailable path is covered by the native run."
else
# The mock refuses vx_device_mpm_query, because it models a control plane and
# has no pipeline to count. This is the only place in CI that exercises the
# runtime's counter-unavailable path, and the claim being checked is precise:
# the trace still has its kernel slices, and NONE of them carries a device
# counter. A zero here would be a number nobody measured.
$CXX $CXXFLAGS -c "$ROOT/tools/grx-prof/main.cpp" -o "$BUILD/grx-prof.o"
$CXX "$BUILD/grx-prof.o" -o "$BUILD/grx-prof"
"$BUILD/grx-prof" --out "$BUILD/prof_mock.json" --quiet -- \
  "$BUILD/test_launch" > "$BUILD/prof_mock.log" 2>&1
python3 - "$BUILD/prof_mock.json" <<'PY'
import json, sys
trace = json.load(open(sys.argv[1]))
launches = [e for e in trace["traceEvents"]
            if e.get("ph") == "X" and e.get("cat") == "launch"]
if not launches:
    print("FAILED: the trace has no kernel slice"); sys.exit(1)
invented = [k for k in launches
            if any(a.startswith("device.") for a in k.get("args", {}))]
if invented:
    print("FAILED: a device counter appeared on a backend that has none:")
    print(" ", invented[0]["args"]); sys.exit(1)
print(f"  ok    {len(launches)} kernel slices, no fabricated device counters")
PY
fi

echo
echo "==> grxify reports the unmappable calls in an awkward port"
if "${RUN[@]}" "$BUILD/grxify" --check "$ROOT/tests/conformance/sample_port.cu" 2>&1; then
  echo "FAILED: grxify should have reported unmappable calls"; exit 1
fi
echo "(the diagnostics above are the expected result)"

echo
echo "==> grx-smi (default config)"
"${RUN[@]}" "$BUILD/grx-smi"

# The analog GEMM line is in the stand-ins section on every device, and on a
# GPU it has to say native: a G100 has no photonic tile. Checked for the text
# and for the JSON, which says the same thing to a consumer that does not read
# prose -- and says it with false, not null, because this much is known.
"${RUN[@]}" "$BUILD/grx-smi" 2>/dev/null |
  grep -qx '    analog GEMM            native (no PTA tile in this build)' || {
    echo "FAILED: grx-smi does not report the GPU's GEMMs as native."; exit 1; }
"${RUN[@]}" "$BUILD/grx-smi" --json 2>/dev/null | tr -d '[:space:]' |
  grep -q '"analogGemm":{"emulated":false,"tilePresent":false,' || {
    echo "FAILED: grx-smi --json does not carry analogGemm as known-native."; exit 1; }
echo "  ok    analog GEMM is reported native on the GPU, in text and in JSON"

echo "==> grx-smi (flagship G100 preset)"
VORTEX_DRIVER=rtlsim \
GRXMOCK_NUM_THREADS=32 GRXMOCK_NUM_WARPS=64 \
GRXMOCK_NUM_CORES=16 GRXMOCK_NUM_CLUSTERS=8 \
GRXMOCK_SOCKET_SIZE=4 GRXMOCK_ISSUE_WIDTH=4 \
GRXMOCK_LOCAL_MEM=262144 GRXMOCK_GLOBAL_MEM=137438953472 \
GRXMOCK_MEM_BANKS=8 GRXMOCK_MEM_BANK_SIZE=17179869184 \
GRXMOCK_CLOCK_MHZ=2000 GRXMOCK_PEAK_BW_MBS=6400000 \
  "${RUN[@]}" "$BUILD/grx-smi"

echo
echo "==> NPU BACKEND GATE: what it decides, against a register model"
# The c930 backend has no Vortex dependency and needs no sysroot, so this runs
# in tier 1 on any machine with a compiler.
#
# test_npu_c930.cc covers the offline half -- register offsets, validation,
# INT8 packing, a GEMM reference -- and says out loud that it cannot reach the
# rest: "[SKIP] Mock mode requires mmap infrastructure". Both bugs were in the
# part it skipped. src/backends/npu_c930/test_npu_c930_model.cc drives the
# backend through four register models instead, two of which are the states a
# machine WITHOUT a c930 produces.
#
# A model is not hardware. Passing here says the backend's logic is right; it
# says nothing about the c930, and no result from it may be reported as the NPU
# working.
NPU_DIR="$ROOT/src/backends/npu_c930"
if [[ -f "$NPU_DIR/test_npu_c930_model.cc" ]]; then
  $CXX -std=c++17 -Wall -Wextra -O1 -I"$NPU_DIR" \
    "$NPU_DIR/test_npu_c930_model.cc" "$NPU_DIR/npu_c930.cpp" \
    -o "$BUILD/test_npu_c930_model"
  "${RUN[@]}" "$BUILD/test_npu_c930_model"

  # The offline suite too, since nothing else built it: src/CMakeLists.txt globs
  # this directory's *.cpp into libgrxrt and never adds the subdirectory, so the
  # test_npu_c930 target it defines was never configured.
  $CXX -std=c++17 -O1 -I"$NPU_DIR" \
    "$NPU_DIR/test_npu_c930.cc" "$NPU_DIR/npu_c930.cpp" \
    -o "$BUILD/test_npu_c930"
  "${RUN[@]}" "$BUILD/test_npu_c930" | tail -3
else
  echo "SKIPPED: no NPU backend in this tree."
fi

echo
echo "==> PTA MODEL GATE: the vendored error model is the one grx930 gates"
# third_party/grx930/pta_tile_model.c is the photonic tile's error model, and
# the analog GEMM gate further down holds grxblasGemmEx to it bit for bit. That
# is worth exactly as much as this copy being the model grx930 holds its RTL to
# -- a vendored copy that quietly dropped an impairment would build, run, and
# be agreed with by everything here. pta_vectors.txt is grx930's answer to
# that: sixteen cases the model must reproduce exactly, checked with a C
# compiler and nothing else.
#
# And then the same check against a model that is deliberately wrong, because a
# gate nobody has watched fail is not a gate. PTA_MODEL_ABLATE_QROUND is the
# model's own ablation switch: it drops the quantiser's rounding term. The
# check has to notice.
PTA_DIR="$ROOT/third_party/grx930"
CC_BIN="${CC:-${CXX%g++}gcc}"
if ! command -v "$CC_BIN" >/dev/null 2>&1; then
  echo "SKIPPED: no C compiler ($CC_BIN) beside $CXX."
else
  $CC_BIN -std=c99 -Wall -Wextra -O2 -I"$PTA_DIR" \
    "$PTA_DIR/pta_vectors_check.c" "$PTA_DIR/pta_tile_model.c" \
    -o "$BUILD/pta_vectors_check"
  "${RUN[@]}" "$BUILD/pta_vectors_check" "$PTA_DIR/pta_vectors.txt" | tail -4
  $CC_BIN -std=c99 -O2 -DPTA_MODEL_ABLATE_QROUND -I"$PTA_DIR" \
    "$PTA_DIR/pta_vectors_check.c" "$PTA_DIR/pta_tile_model.c" \
    -o "$BUILD/pta_vectors_check_ablated"
  if "${RUN[@]}" "$BUILD/pta_vectors_check_ablated" "$PTA_DIR/pta_vectors.txt" \
       > "$BUILD/pta_vectors_ablated.log" 2>&1; then
    echo "  FAIL  a model with its quantiser's rounding removed still passed"
    echo "        the vector check. The check is not checking the model."
    exit 1
  fi
  echo "  ok    and a model with the quantiser's rounding removed fails it"
fi

echo
echo "==> PTA CHIPLET TWIN GATE: the chiplet's map, with that model behind it"
# The board plan's X5. src/backends/pta_chiplet/pta_chiplet_twin.c presents the
# register map of docs/designs/pta_chiplet_regmap.md, and the model the gate
# above has just held to grx930's vectors is what answers behind it. The gate
# drives the map -- identity, the per-GEMM seed, the completion contract behind
# a link, the calibration engine's words -- and holds every GEMM and every
# calibration to the model called directly, on a device the twin never sees.
#
# It also points the c930 backend's own register reader at the twin, through a
# change of base and nothing else, which is the map's claim that one driver
# addresses both.
#
# A twin is not a chiplet, and there is no chiplet. Passing here says the map
# can be implemented as written and that this implementation is the model.
#
# Then five twins that are each wrong in one way -- a GEMM that runs on
# PTA_SEED itself, a command taken into a calibrating tile, a MODEL_RST
# honoured under a running command, an activation stage whose shift truncates,
# and one whose held operands outlive the command after them -- and the gate
# has to fail against each.
TWIN_DIR="$ROOT/src/backends/pta_chiplet"
if ! command -v "$CC_BIN" >/dev/null 2>&1; then
  echo "SKIPPED: no C compiler ($CC_BIN) beside $CXX."
else
  twin_build() {   # $1: the output; then any -D for the twin
    local out="$1"; shift
    $CC_BIN -std=c99 -Wall -Wextra -Wpedantic -O2 "$@" -I"$PTA_DIR" -I"$TWIN_DIR" \
      -c "$TWIN_DIR/pta_chiplet_twin.c" -o "$out.twin.o"
    $CC_BIN -std=c99 -O2 -I"$PTA_DIR" -c "$PTA_DIR/pta_tile_model.c" -o "$out.model.o"
    $CXX -std=c++17 -Wall -Wextra -O1 -I"$TWIN_DIR" -I"$PTA_DIR" -I"$NPU_DIR" \
      "$TWIN_DIR/test_pta_chiplet_twin.cc" "$NPU_DIR/npu_c930.cpp" \
      "$out.twin.o" "$out.model.o" -o "$out"
  }
  twin_build "$BUILD/test_pta_chiplet_twin"
  "${RUN[@]}" "$BUILD/test_pta_chiplet_twin" > "$BUILD/pta_chiplet_twin.log" 2>&1 || {
    echo "  FAIL  the twin does not hold to its map, or to the model:"
    grep -E "^  FAIL" "$BUILD/pta_chiplet_twin.log" | head -12 | sed 's/^/      /'
    exit 1
  }
  echo "  ok    $(grep -E '^[0-9]+ checks, 0 failed$' "$BUILD/pta_chiplet_twin.log")"
  for ablation in SEED CAL_GUARD RST_GUARD ACT_ROUND HELD_GUARD; do
    twin_build "$BUILD/test_pta_chiplet_twin_$ablation" "-DPTA_TWIN_ABLATE_$ablation"
    if "${RUN[@]}" "$BUILD/test_pta_chiplet_twin_$ablation" \
         > "$BUILD/pta_chiplet_twin_$ablation.log" 2>&1; then
      echo "  FAIL  a twin built with PTA_TWIN_ABLATE_$ablation still passed."
      echo "        The gate is not checking what that switch breaks."
      exit 1
    fi
    echo "  ok    and a twin built with PTA_TWIN_ABLATE_$ablation fails it:" \
         "$(grep -cE '^  FAIL' "$BUILD/pta_chiplet_twin_$ablation.log") checks"
  done

  # THE DRIVER, against that twin and against windows and links that
  # misbehave. pta_chiplet.cpp is the half of the chiplet's support that would
  # meet hardware, and there is none, so everything it decides is a response to
  # what a window and a link do: nothing behind the window, a tile that never
  # stops being busy, a link that will not take a command and one that loses
  # it. It is held to the model through the twin, and to the c930 backend's
  # reader field for field. No runtime, so it runs here in tier 1, and on two
  # builds in the one process: the chiplet's working geometry, 128 x 64 (the
  # board plan's B10, as revised), and the 256 x 64 it was first settled at.
  $CXX -std=c++17 -Wall -Wextra -O1 -I"$TWIN_DIR" -I"$PTA_DIR" -I"$NPU_DIR" \
    "$TWIN_DIR/test_pta_chiplet_driver.cc" "$TWIN_DIR/pta_chiplet.cpp" \
    "$NPU_DIR/npu_c930.cpp" "$BUILD/test_pta_chiplet_twin.twin.o" \
    "$BUILD/test_pta_chiplet_twin.model.o" -o "$BUILD/test_pta_chiplet_driver"
  "${RUN[@]}" "$BUILD/test_pta_chiplet_driver" > "$BUILD/pta_chiplet_driver.log" 2>&1 || {
    echo "  FAIL  the chiplet's driver:"
    grep -E "^  FAIL" "$BUILD/pta_chiplet_driver.log" | head -12 | sed 's/^/      /'
    exit 1
  }
  echo "  ok    the driver, against the twin at 128 x 64 and at 256 x 64:" \
       "$(grep -E '^[0-9]+ checks, 0 failed$' "$BUILD/pta_chiplet_driver.log")"

  # THE FIRST BOARD'S QUEUE (docs/designs/pta_board_transport.md). There the PTA
  # is a module of its own on the GRX930 host, and its work goes through a ring
  # of descriptors in host memory and a doorbell on its BAR's second page.
  # pta_chiplet_module.c models the module: that queue, in front of the same
  # twin. The gate holds it to the design with descriptors written by hand --
  # every way a command ends, the order its lines go out in, a halt, a teardown
  # and a reset -- and holds the driver's transport through it to the twin's
  # own call, bit for bit, on both tiles.
  #
  # Then five modules that are each wrong in one way -- a record before its
  # results, a refusal that reports an index, bit 16 ignored, a dropped command
  # whose results are written after the host ended it, and a doorbell taken
  # whatever it says -- and the gate has to fail against each.
  queue_build() {   # $1: the output; then any -D for the module
    local out="$1"; shift
    $CC_BIN -std=c99 -Wall -Wextra -Wpedantic -O2 "$@" -I"$PTA_DIR" -I"$TWIN_DIR" \
      -c "$TWIN_DIR/pta_chiplet_module.c" -o "$out.module.o"
    $CXX -std=c++17 -Wall -Wextra -O1 -I"$TWIN_DIR" -I"$PTA_DIR" \
      "$TWIN_DIR/test_pta_chiplet_queue.cc" "$TWIN_DIR/pta_chiplet.cpp" "$out.module.o" \
      "$BUILD/test_pta_chiplet_twin.twin.o" "$BUILD/test_pta_chiplet_twin.model.o" -o "$out"
  }
  queue_build "$BUILD/test_pta_chiplet_queue"
  "${RUN[@]}" "$BUILD/test_pta_chiplet_queue" > "$BUILD/pta_chiplet_queue.log" 2>&1 || {
    echo "  FAIL  the first board's queue:"
    grep -E "^  FAIL" "$BUILD/pta_chiplet_queue.log" | head -12 | sed 's/^/      /'
    exit 1
  }
  echo "  ok    the queue, and the driver through it, at 128 x 64 and at 256 x 64:" \
       "$(grep -E '^[0-9]+ checks, 0 failed$' "$BUILD/pta_chiplet_queue.log")"
  for ablation in RECORD_FIRST REFUSED_INDEX AFTER_SUCCESS ORPHAN DOORBELL; do
    queue_build "$BUILD/test_pta_chiplet_queue_$ablation" "-DPTA_MODULE_ABLATE_$ablation"
    if "${RUN[@]}" "$BUILD/test_pta_chiplet_queue_$ablation" \
         > "$BUILD/pta_chiplet_queue_$ablation.log" 2>&1; then
      echo "  FAIL  a module built with PTA_MODULE_ABLATE_$ablation still passed."
      echo "        The gate is not checking what that switch breaks."
      exit 1
    fi
    echo "  ok    and a module built with PTA_MODULE_ABLATE_$ablation fails it:" \
         "$(grep -cE '^  FAIL' "$BUILD/pta_chiplet_queue_$ablation.log") checks"
  done
fi

echo
echo "==> NPU GROUNDWORK: a device with no pipeline refuses launches"
# Phase 7 begins here, before there is an NPU to talk to. The c930 NPU is a
# systolic array with no SIMT pipeline, and grxcp_architecture.md section 6
# fixes the contract: grxLaunchKernel on it returns grxErrorNotSupported and
# does NOT silently fall back to the GPU. A fallback would give the right answer
# on the wrong engine, which is invisible until someone measures.
#
# Run TWICE. The refusal on its own would pass against a runtime that refused
# every launch on every device, so the default configuration is the control.
echo "--- a device reporting zero warps"
GRXMOCK_NUM_WARPS=0 "${RUN[@]}" "$BUILD/test_no_kernel_launch"
echo "--- control: the same binary on the default device, which CAN launch"
"${RUN[@]}" "$BUILD/test_no_kernel_launch"

echo
echo "==> CMAKE GATE: the project's own build system configures and builds"
# Everything above this line compiles GRXCP by hand, because that is what a
# mock build needs. Nothing checked that CMakeLists.txt worked -- and it did
# not, from the first commit until the GRX930 team asked whether
# `cmake -DGRXCP_ENABLE_NPU=ON` builds. The top-level file had
# `if(X) add_subdirectory(y) endif()` on one line, which CMake parses as an
# error and not as a terse spelling; src/CMakeLists.txt and cmake/grxrt.pc.in
# did not exist at all. A build system nobody runs is a build system that does
# not work, and this project ships one to its users.
#
# The NPU flag is checked HERE rather than left to be discovered, and it is
# checked for REFUSING: there is no src/backends/npu_c930/ in this tree, so a
# configure that succeeded with the flag on would be a GPU build wearing an NPU
# flag. See docs/designs/grxcp_roadmap.md phase 7.
if [[ -n "$HOST_TRIPLE" ]]; then
  echo "SKIPPED: cross build; the cmake gate runs on the native host."
elif ! command -v cmake >/dev/null 2>&1; then
  echo "SKIPPED: no cmake on this machine."
else
  CMBUILD="$BUILD/cmake"
  rm -rf "$CMBUILD"
  # The same PKG_CONFIG_PATH the rest of this script uses, so cmake finds the
  # sysroot's .pc files rather than reporting the project broken when the only
  # thing missing is a search path.
  export PKG_CONFIG_PATH="${VORTEX_PATH:+$VORTEX_PATH/lib/pkgconfig:}${PKG_CONFIG_PATH:-}"
  cmake -S "$ROOT" -B "$CMBUILD" -DCMAKE_BUILD_TYPE=Release \
    -DGRXCP_USE_MOCK_DRIVER=ON \
    -DGRXCP_VORTEX_INCLUDE_DIR="$VORTEX_INCLUDE" \
    > "$CMBUILD.log" 2>&1 || {
      echo "FAILED: cmake could not configure this project."
      tail -20 "$CMBUILD.log" | sed 's/^/        /'; exit 1; }
  cmake --build "$CMBUILD" -j"$(nproc 2>/dev/null || echo 4)" \
    >> "$CMBUILD.log" 2>&1 || {
      echo "FAILED: cmake configured but could not build."
      grep -E "error:" "$CMBUILD.log" | head -10 | sed 's/^/        /'; exit 1; }
  echo "  ok    configured and built"

  # Every library and tool the file claims to produce, produced.
  missing=0
  for f in libgrxrt.so src/libs/libgrxblas.so src/libs/libgrxdnn.so \
           tools/grx-smi tools/grxcc tools/grxify; do
    [[ -e "$CMBUILD/$f" ]] || { echo "  FAIL  cmake did not build $f"; missing=1; }
  done
  [[ $missing -eq 0 ]] || exit 1
  echo "  ok    grxrt, grxblas, grxdnn and the tools are all present"
  # The twin needs no flag, so the default configuration has to have built it.
  if [[ ! -x "$CMBUILD/src/backends/pta_chiplet/test_pta_chiplet_twin" ]]; then
    echo "  FAIL  cmake did not build the PTA chiplet twin's gate"; exit 1
  fi
  echo "  ok    and so is the PTA chiplet twin's gate, which needs no flag"
  if [[ ! -x "$CMBUILD/src/backends/pta_chiplet/test_pta_chiplet_driver" ]]; then
    echo "  FAIL  cmake did not build the PTA chiplet driver's gate"; exit 1
  fi
  if [[ ! -x "$CMBUILD/src/backends/pta_chiplet/test_pta_chiplet_queue" ]]; then
    echo "  FAIL  cmake did not build the first board's queue gate"; exit 1
  fi

  # The NPU flag, which is the thing the GRX930 team asked about. Both
  # configurations are built, because "the GPU path is unchanged when the flag
  # is off" is a claim and not an assumption.
  if ! cmake -S "$ROOT" -B "$BUILD/cmake-npu" -DGRXCP_ENABLE_NPU=ON \
       -DGRXCP_USE_MOCK_DRIVER=ON \
       -DGRXCP_VORTEX_INCLUDE_DIR="$VORTEX_INCLUDE" \
       > "$BUILD/cmake-npu.log" 2>&1 ||
     ! cmake --build "$BUILD/cmake-npu" -j"$(nproc 2>/dev/null || echo 4)" \
       >> "$BUILD/cmake-npu.log" 2>&1; then
    echo "  FAIL  -DGRXCP_ENABLE_NPU=ON does not build."
    grep -E "error:|Error|CMake Error" "$BUILD/cmake-npu.log" | head -8 |
      sed 's/^/        /'
    exit 1
  fi
  echo "  ok    -DGRXCP_ENABLE_NPU=ON configures and builds"

  # The flag has to reach the COMPILER, not just the source glob. It did not:
  # npu_c930.cpp was compiled into libgrxrt while every #ifdef GRXCP_ENABLE_NPU
  # block in context.cpp compiled to nothing, so the build contained the backend
  # and could not enumerate the device it drives. The test targets next to the
  # backend were never configured either.
  for t in test_npu_c930 test_npu_c930_model test_npu_c930_shim; do
    if [[ ! -x "$BUILD/cmake-npu/src/backends/npu_c930/$t" ]]; then
      echo "  FAIL  the NPU build did not produce $t"
      exit 1
    fi
  done
  echo "  ok    the NPU backend's own test targets were configured and built"

  # AND THE NPU MUST NOT BE ENUMERATED HERE. There is no c930 in CI. A build
  # flag says what code exists, not what hardware is attached, and a device that
  # appears in grx-smi on a machine that has none is the failure this whole
  # section exists to prevent.
  npu_seen="$("$BUILD/cmake-npu/tools/grx-smi" 2>/dev/null | grep -c 'NPU' || true)"
  if [[ "$npu_seen" != "0" ]]; then
    echo "  FAIL  a GRX930 NPU was enumerated on a machine that has none:"
    "$BUILD/cmake-npu/tools/grx-smi" 2>&1 | grep -i npu | sed 's/^/        /'
    exit 1
  fi
  echo "  ok    and no NPU is enumerated on this machine, which has none"

  # AND RUN THEM. Every add_test() in this project was registered into a suite
  # nothing invoked: this gate built the cmake tree and checked that binaries
  # EXISTED. Twenty-three tests were compiled every run and executed never,
  # which is how a segfault lived in tests/libs/test_grxdnn_gelu.cpp -- reached
  # only through ctest, because ctest runs it from the build tree where its
  # reference vectors are not, and only in the NPU configuration, where the
  # probe it then reaches read an uninitialised handle.
  #
  # Exit 77 is honoured as a skip by SKIP_RETURN_CODE, so the gates that need a
  # device or a compiled .vxbin report "skipped" here rather than passing
  # vacuously or failing for being unable to run. A test that cannot run says
  # so; a test that fails is a failure.
  if ! ctest --test-dir "$BUILD/cmake-npu" --output-on-failure \
       > "$BUILD/ctest-npu.log" 2>&1; then
    echo "  FAIL  ctest on the NPU configuration:"
    grep -E "\(Failed\)|\*\*\*Failed" "$BUILD/ctest-npu.log" | head -8 |
      sed 's/^/        /'
    exit 1
  fi
  printf "  ok    ctest: %s\n" \
    "$(grep -oE '[0-9]+% tests passed.*' "$BUILD/ctest-npu.log" | head -1)"
  # Count the SUMMARY lines only. ctest names a skipped test twice -- once as it
  # runs and once in the closing list -- so a bare `grep -c Skipped` reports
  # double, which is how the first version of this line claimed 22 skips out of
  # 24 tests.
  printf "        %s skipped -- each needs a device, a compiled kernel or a backend this build lacks\n" \
    "$(grep -cE '^[[:space:]]+[0-9]+ - .* \(Skipped\)' \
        "$BUILD/ctest-npu.log" || echo 0)"

  # THE ANALOG GEMM GATE, BY NAME. It ran inside the ctest above; it is run
  # again here, on its own, for two reasons. A skip is honoured by ctest and
  # must not be honoured for this one in this configuration -- an NPU build has
  # the tile model, so exit 77 here would mean the gate did not run and nothing
  # said so. And the result is the thing a reader of this log is looking for:
  # grxblasGemmEx on the photonic tile, held bit for bit to the vendored model
  # and to tests/libs/pta_gemm_golden.txt.
  #
  # To move the golden data: tests/libs/test_grxblas_pta --regenerate, from
  # tests/libs, and the diff goes in the same change as whatever moved it.
  echo
  echo "==> ANALOG GEMM GATE: grxblasGemmEx on the tile, bitwise against the model"
  if ( cd "$ROOT/tests/libs" && "$BUILD/cmake-npu/tests/test_grxblas_pta" ) \
       > "$BUILD/analog-gemm-gate.log" 2>&1; then rc=0; else rc=$?; fi
  grep -E '^  (ok|FAIL|note) ' "$BUILD/analog-gemm-gate.log" | sed 's/^/  /'
  if [[ $rc -ne 0 ]]; then
    [[ $rc -eq 77 ]] && echo "  FAIL  the gate SKIPPED. An NPU build has the tile model; it must run."
    echo "FAILED: analog GEMM gate (exit $rc)"
    exit 1
  fi
  tail -1 "$BUILD/analog-gemm-gate.log"

  # AND THE OTHER HALF: how far the model's answer is from the product. Not a
  # zero-tolerance gate, by design -- an analog GEMM is not the product, and a
  # tolerance on that would be a number somebody fitted. Each impairment's
  # contribution is PREDICTED from the configuration the device reports, and
  # the measurement has to land within a stated band of the prediction, above
  # and below: too little error is an impairment that is not being applied.
  # The table is printed every run because it is the result; a point that has
  # moved since tests/libs/pta_gemm_distribution.txt was recorded is printed
  # as MOVED and is not, by itself, a failure.
  echo
  echo "==> ANALOG GEMM REPORT: the tile against the product, predicted and measured"
  if ( cd "$ROOT/tests/libs" && "$BUILD/cmake-npu/tests/test_grxblas_pta_dist" ) \
       > "$BUILD/analog-gemm-report.log" 2>&1; then rc=0; else rc=$?; fi
  grep -E '^  ((ok|FAIL|note|MOVED|point) |v[01]-)' "$BUILD/analog-gemm-report.log" | sed 's/^/  /'
  if [[ $rc -ne 0 ]]; then
    [[ $rc -eq 77 ]] && echo "  FAIL  the report SKIPPED. An NPU build has the tile model; it must run."
    echo "FAILED: analog GEMM report (exit $rc)"
    exit 1
  fi
  tail -1 "$BUILD/analog-gemm-report.log"

  # THE PTA CHIPLET, AS A DEVICE THE RUNTIME ENUMERATES. The board plan's S4,
  # and its own configuration: -DGRXCP_ENABLE_PTA=ON with the NPU flag OFF, so
  # that neither backend is found to depend on the other. Only what the two
  # gates below need is built.
  #
  # There is no chiplet, and no call in the GPU's driver that would find one,
  # so the only way a PTA device exists is the seam in pta_chiplet_testing.h
  # with the digital twin behind it. A device reached that way says it is a
  # model, and nothing below may be reported as a chiplet working.
  echo
  echo "==> PTA CHIPLET DEVICE GATE: the chiplet's twin, as a device grxcp can see"
  if ! cmake -S "$ROOT" -B "$BUILD/cmake-pta" -DGRXCP_ENABLE_PTA=ON \
       -DGRXCP_USE_MOCK_DRIVER=ON \
       -DGRXCP_VORTEX_INCLUDE_DIR="$VORTEX_INCLUDE" \
       > "$BUILD/cmake-pta.log" 2>&1 ||
     ! cmake --build "$BUILD/cmake-pta" -j"$(nproc 2>/dev/null || echo 4)" \
       --target test_pta_chiplet_device test_grxblas_pta_chiplet test_wake_word_m1 grx-smi \
       >> "$BUILD/cmake-pta.log" 2>&1; then
    echo "  FAIL  -DGRXCP_ENABLE_PTA=ON does not build."
    grep -E "error:|Error|CMake Error" "$BUILD/cmake-pta.log" | head -8 |
      sed 's/^/        /'
    exit 1
  fi
  echo "  ok    -DGRXCP_ENABLE_PTA=ON configures and builds, with the NPU flag off"

  # A BUILD FLAG IS NOT A CHIPLET. With the backend compiled in and nothing
  # attached through the seam, no PTA device may appear: there is no hardware
  # path that could have found one.
  pta_seen="$("$BUILD/cmake-pta/tools/grx-smi" 2>/dev/null | grep -c 'PTA chiplet' || true)"
  if [[ "$pta_seen" != "0" ]]; then
    echo "  FAIL  a PTA chiplet was enumerated with nothing attached:"
    "$BUILD/cmake-pta/tools/grx-smi" 2>&1 | grep -i 'pta chiplet' | sed 's/^/        /'
    exit 1
  fi
  echo "  ok    and no PTA device is enumerated with nothing attached to the seam"

  # The device: what it reports, what it refuses, and the state every chiplet
  # is in off a model -- a window and no link. Then the GEMM, through
  # grxSetDevice and grxblasGemmEx, held bit for bit to the model built from
  # the device property alone. A skip is a failure in this configuration: the
  # backend and the twin are both here, so exit 77 would mean a gate did not
  # run and nothing said so.
  #
  # EACH ON TWO TILES: the chiplet's working geometry, 128 x 64 (the board
  # plan's B10, as revised), and the 256 x 64 it was first settled at. One run
  # is one tile, because enumeration happens once in a process, so the tile is
  # the gate's argument. Which tile a run was ON is then read back out of its
  # log, from the line the gate prints off the device property: a gate that
  # ignored its argument would run one tile twice and be reported as both.
  #
  # AND THE GEMM AGAIN THROUGH THE FIRST BOARD'S QUEUE: the same grxBLAS gate,
  # with the twin behind the module and no link, so that every GEMM goes
  # through the ring or does not run. Which transport a run went through is
  # read back out of its log as the tile is, from the line the gate prints off
  # the module's own PTQ_HEAD: a run that ignored "queue" would put nothing
  # through the ring.
  for gate in "unit:test_pta_chiplet_device:link" "libs:test_grxblas_pta_chiplet:link" \
              "libs:test_grxblas_pta_chiplet:queue"; do
    dir="${gate%%:*}"; rest="${gate#*:}"; name="${rest%%:*}"; how="${rest##*:}"
    for tile in 128x64 256x64; do
      args=("$tile"); [[ "$how" == "queue" ]] && args+=(queue)
      log="$BUILD/$name.$tile.$how.log"
      echo "--- $name, on a $tile tile, through the $how"
      if ( cd "$ROOT/tests/$dir" && "$BUILD/cmake-pta/tests/$name" "${args[@]}" ) \
           > "$log" 2>&1; then rc=0; else rc=$?; fi
      grep -E '^  (ok|FAIL|note) ' "$log" | sed 's/^/  /'
      if [[ $rc -ne 0 ]]; then
        [[ $rc -eq 77 ]] && echo "  FAIL  $name SKIPPED. A PTA build has the backend and the twin; it must run."
        echo "FAILED: $name on a $tile tile, through the $how (exit $rc)"
        exit 1
      fi
      if ! grep -qE "^  note  tile $tile, " "$log"; then
        echo "  FAIL  $name was asked for a $tile tile, and its device does not report one."
        exit 1
      fi
      if [[ "$how" == "queue" ]] && ! grep -qE "^  note  transport queue, [1-9][0-9]* commands" "$log"; then
        echo "  FAIL  $name was asked for the queue, and nothing went through the ring."
        exit 1
      fi
      tail -1 "$log"
    done
  done

  # THE WAKE-WORD M1 GATE (docs/designs/wake_word_kit.md). Its golden is in the
  # tree and was generated from the error model, so this runs on a clean
  # checkout with no --regenerate step. A skip is a failure here: the PTA
  # backend, the twin and the tile model are all in this configuration.
  echo
  echo "==> WAKE-WORD M1 GATE: an int8 MLP on the twin, against the tree's golden"
  for tile in 128x64 256x64; do
    log="$BUILD/wake-word-m1.$tile.log"
    echo "--- test_wake_word_m1 on a $tile tile"
    if "$BUILD/cmake-pta/tests/test_wake_word_m1" "$tile" > "$log" 2>&1; then rc=0; else rc=$?; fi
    grep -E '^  (ok|FAIL|note) ' "$log" | sed 's/^/  /'
    if [[ $rc -ne 0 ]]; then
      [[ $rc -eq 77 ]] && echo "  FAIL  the gate SKIPPED. A PTA build has the backend and the twin; it must run."
      echo "FAILED: the wake-word M1 gate on a $tile tile (exit $rc)"
      exit 1
    fi
    if ! grep -q "tile $tile " "$log"; then
      echo "  FAIL  the gate was asked for a $tile tile, and its device does not report one."
      exit 1
    fi
    tail -1 "$log"
  done
fi

echo "all mock checks passed"

# THE HOST MATRIX, run rather than merely available.
#
# The GRX930's host half is a RISC-V64 SoC, not an x86 box, and this script has
# been able to cross-build and RUN the whole mock stack under qemu-user since
# phase 4 -- behind a flag nobody's CI passed. "Available" is not "checked": a
# leg that is never invoked reports nothing, which is how the riscv64 host came
# to be an untested configuration in a phase whose scope names it.
#
# It costs 15 seconds against the native leg's 33, measured, and it runs every
# gate above except the two that say why they cannot (the cmake gate is native,
# grx-prof needs a child process).
if [[ -z "$HOST_TRIPLE" && "${GRXCP_NO_HOST_MATRIX:-0}" != "1" ]]; then
  echo
  echo "==> HOST MATRIX: the same stack, cross-built and RUN for riscv64"
  # VORTEX_PATH is inherited and the child re-derives both include directories
  # from pkg-config. Forwarding --vortex-include INSTEAD would hand it only the
  # runtime one and skip the block that finds the kernel headers -- which is
  # exactly what happened here first: profile.cpp could not find VX_types.h,
  # sitting in the directory the parent had already located and not passed on.
  if [[ -n "${VORTEX_PATH:-}" ]]; then
    bash "$0" --host riscv64-linux-gnu
  else
    bash "$0" --vortex-include "$VORTEX_INCLUDE" --host riscv64-linux-gnu
  fi
fi
