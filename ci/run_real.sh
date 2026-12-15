#!/usr/bin/env bash
# Tier 2: build GRXCP against a real GRX-G100 sysroot and run the gates that
# the mock driver cannot answer.
#
# What this proves that ci/build_mock.sh does not: the runtime links against
# the actual driver with no source changes, the device it reports is the one
# the simulator actually models, and data moves through the real command
# processor rather than through a std::memcpy in a test fixture.
#
# It also runs the kernel gates when the device toolchain is available --
# vecadd (the phase 1 exit gate), the WMMA tile, the DXA async copy, the cycle
# probe, and grxBLAS sgemm -- each computing on the device and checked on the
# host. The last section is a REPORT rather than a gate: sgemm v0's cost in
# device cycles, which is the baseline the tuned kernel has to beat.
#
#   export VORTEX_PATH=<sysroot>          # see ci/build_sysroot.sh
#   ./ci/run_real.sh [--driver simx] [--grxgpu <path>] [--tooldir <path>] \
#                    [--only <gate> | --list]
#
# Without --grxgpu and a toolchain the kernel gate is skipped and said so
# explicitly, rather than quietly reporting a pass over work that never ran.
#
# --only NAME runs one gate and the gates that leave the artifacts it reads;
# --list prints the names. A full run stops at the first failure, which is
# right for a pass but wrong for a contributor working on a later gate -- on an
# rv32 sysroot the run stops at the wide-tile gate, and every gate after it has
# to be reachable on its own.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD="$ROOT/build-real"
DRIVER="${VORTEX_DRIVER:-simx}"
GRXGPU="${GRXGPU:-}"
TOOLDIR="${TOOLDIR:-$HOME/tools}"
ONLY=""

# The gates, in file order. Each is a section of this script wrapped in
# `if gate_wanted <key>; then`, so a full run executes every one and --only
# skips the rest instead of stopping at them.
GATE_KEYS=(phase0 unit e2e phase1 warp cg prof sanitize tensor
           tensor_second_cta streams_overlap barrier cycles dxa texture
           grxblas_build grxblas wakeword sgemm_rb grxdnn ising gelu attention_lib
           phase6 graph_fusion sgemm_crossover block_cycles block_sgemm cross_library
           kernel_loops phase3 sgemv attention_stages perf phase4 host_matrix
           samples showcase conformance)
GATE_TITLES=(
  "PHASE 0 GATE: grx-smi on a real $DRIVER device"
  "unit tests on a real $DRIVER device"
  "end-to-end: a CUDA source, translated, compiled, linked, run on $DRIVER"
  "PHASE 1 GATE: compile a kernel, run it, check the arithmetic"
  "WARP GATE: shuffle and vote against CUDA semantics"
  "CG GATE: cooperative groups, up to and including the grid barrier"
  "PROF GATE: a Perfetto trace, and counters that respond to the work"
  "SANITIZE GATE: planted memory bugs, found and located to the line"
  "TENSOR GATE: one WMMA tile, checked exactly against a CPU reference"
  "WATCH: is the tensor unit still deadlocking on a second CTA"
  "WATCH: do two streams overlap yet"
  "BARRIER GATE: is __syncthreads() still surviving divergence"
  "CYCLE GATE: does the device cycle probe measure work"
  "DXA GATE: an asynchronous tile copy, checked element for element"
  "TEXTURE GATE: grx::tex2D against PyTorch's grid_sample"
  "grxBLAS: library builds"
  "GRXBLAS GATES: level 1, level 2, sgemm and GemmEx vs a CPU reference"
  "WAKE-WORD M2: fp16 DS-CNN, im2col + GemmEx + SIMT depthwise"
  "SGEMM_RB GATE: the register-blocked kernel against the reference one"
  "grxDNN GATE: softmax and layer norm vs a CPU reference"
  "ISING GATE: SIMT and tensor paths, bitwise against the CPU"
  "GELU GATE: two forms vs PyTorch, batched bias bitwise vs the CPU"
  "ATTENTION GATE: grxdnnAttentionForward against PyTorch"
  "PHASE 6 EXIT GATE: a transformer block, end to end, against PyTorch"
  "GRAPH FUSION: batched QKV bias, bias+GELU, mask+softmax, and launch cycles"
  "SGEMM CROSSOVER GATE: is the kernel-selection rule still right"
  "BLOCK CYCLES: where a transformer block's cycles actually go"
  "BLOCK SGEMM IN SITU: is the kernel rule right where the GEMMs live"
  "CROSS-LIBRARY GATE: grxBLAS and grxDNN in one process"
  "KERNEL LOOP GATE: the shape of what actually shipped"
  "PHASE 3 EXIT GATE: scalar against tensor, in device cycles"
  "SGEMV COST: both traversals, in device cycles"
  "ATTENTION, ONE LAUNCH AT A TIME: what the largest stage is made of"
  "PERF BASELINE GATE: measured cycles against ci/perf/baselines/"
  "PHASE 4 GATE: grxcc compiles one file with <<<>>> and it runs"
  "HOST MATRIX GATE: grxcc targets a host that is not this one"
  "CUDA SAMPLES GATE: eleven CUDA programs, compiled unmodified"
  "SHOWCASE GATE: the workload recorded on simx and rtlsim, and a bundle that validates"
  "conformance report against the real device"
)

list_gates() {
  local i
  for i in "${!GATE_KEYS[@]}"; do
    printf '  %-18s %s\n' "${GATE_KEYS[$i]}" "${GATE_TITLES[$i]}"
  done
}

gate_known() {
  local k
  for k in "${GATE_KEYS[@]}"; do [[ "$k" == "$1" ]] && return 0; done
  return 1
}

# A gate that only READS an artifact must name the gate that writes it, or
# --only would run it against a tree that never built the thing. The list is
# deliberately short: it is only the cross-section dependencies, not the common
# setup, which always runs.
gate_prereqs() {
  # Two kinds of artifact are passed between sections: the library object
  # files, and the .vxbin modules the libraries LOAD at call time. A gate that
  # links grxblas.o but runs without a module does not fail -- the library
  # says "no device kernels; skipping" and the gate passes having done
  # nothing -- so the module's section is the prerequisite, not the object's.
  #
  # grxdnn is that section for every library gate after it: it builds
  # grxlibs_kernels.vxbin, the image both libraries try FIRST, so a gate run
  # alone measures the same binary a full pass does. The grxblas section's
  # grxblas_kernels.vxbin is the fallback, and it is a different image -- the
  # wide-tile sweep reports a different number against it.
  case "$1" in
    phase4)                             echo phase1 ;;
    grxblas)                            echo grxblas_build ;;
    wakeword)                           echo grxdnn ;;
    sgemm_rb)                           echo grxdnn ;;
    grxdnn)                             echo grxblas_build ;;
    ising)                              echo grxdnn ;;
    gelu)                               echo grxdnn ;;
    attention_lib)                      echo grxdnn ;;
    phase6)                             echo grxdnn ;;
    graph_fusion)                       echo grxdnn ;;
    sgemm_crossover)                    echo grxdnn ;;
    block_cycles)                       echo grxdnn ;;
    block_sgemm)                        echo block_cycles ;;
    cross_library)                      echo grxblas grxdnn ;;
    kernel_loops)                       echo grxdnn ;;
    phase3)                             echo grxdnn ;;
    sgemv)                              echo grxdnn ;;
    attention_stages)                   echo grxdnn ;;
    perf)                               echo block_cycles phase3 sgemv attention_stages ;;
  esac
}

# True when gate $1 should run: everything, unless --only named one, in which
# case just that gate and what it needs, transitively.
gate_wanted() {
  [[ -z "$ONLY" ]] && return 0
  local want=("$ONLY") seen=() k p
  while [[ ${#want[@]} -gt 0 ]]; do
    k="${want[0]}"
    want=("${want[@]:1}")
    [[ " ${seen[*]-} " == *" $k "* ]] && continue
    seen+=("$k")
    [[ "$k" == "$1" ]] && return 0
    # Word splitting is the point: gate_prereqs prints one or more names on a
    # line, and a line read whole would name a gate that does not exist.
    for p in $(gate_prereqs "$k"); do want+=("$p"); done
  done
  return 1
}

# A section that skips its whole gate says so through here, so the final line
# cannot call a gate that did nothing a pass. A sub-check that skips inside a
# gate that ran keeps its plain echo: the gate did its work.
GATE_SKIPPED=0
skip_gate() {
  GATE_SKIPPED=1
  echo "$@"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --driver)  DRIVER="$2"; shift 2 ;;
    --grxgpu)  GRXGPU="$2"; shift 2 ;;
    --tooldir) TOOLDIR="$2"; shift 2 ;;
    --only)    ONLY="$2"; shift 2 ;;
    --list)    list_gates; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done

if [[ -n "$ONLY" ]] && ! gate_known "$ONLY"; then
  echo "error: no gate named '$ONLY'. --list prints the names." >&2
  exit 2
fi

if [[ -z "${VORTEX_PATH:-}" || ! -f "$VORTEX_PATH/lib/pkgconfig/vortex-runtime.pc" ]]; then
  echo "error: VORTEX_PATH must point at an installed GRX-G100 sysroot." >&2
  echo "       Build one with: ./ci/build_sysroot.sh --grxgpu <path>" >&2
  exit 1
fi

export PKG_CONFIG_PATH="$VORTEX_PATH/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="$VORTEX_PATH/runtime/lib:${LD_LIBRARY_PATH:-}"
export VORTEX_DRIVER="$DRIVER"

CXX="${CXX:-g++}"
CXXFLAGS="-std=c++17 -Wall -Wextra -O1 -g -I$ROOT/include $(pkg-config --cflags vortex-runtime)"
LIBS="$(pkg-config --libs vortex-runtime)"

mkdir -p "$BUILD"

echo "==> compiling the runtime against the real driver"
OBJS=()
for src in "$ROOT"/src/runtime/*.cpp; do
  obj="$BUILD/$(basename "${src%.cpp}").o"
  $CXX $CXXFLAGS -c "$src" -o "$obj"
  OBJS+=("$obj")
done

echo "==> building tools"
for tool in grx-smi grx-conform; do
  $CXX $CXXFLAGS -c "$ROOT/tools/$tool/main.cpp" -o "$BUILD/$tool.o"
  $CXX "${OBJS[@]}" "$BUILD/$tool.o" $LIBS -o "$BUILD/$tool"
done
$CXX $CXXFLAGS -c "$ROOT/tools/grxify/main.cpp" -o "$BUILD/grxify.o"
$CXX "$BUILD/grxify.o" -o "$BUILD/grxify"
# grx-sanitize and grx-prof run a program and read its report; neither opens a
# device, so they link no more than grxify does. grxcc is the same shape: it
# rewrites text and shells out to a compiler, so a machine that only COMPILES
# for GRX-G100 needs no driver installed to build it.
for tool in grx-sanitize grx-prof grxcc; do
  $CXX $CXXFLAGS -c "$ROOT/tools/$tool/main.cpp" -o "$BUILD/$tool.o"
  $CXX "$BUILD/$tool.o" -o "$BUILD/$tool"
done

if gate_wanted phase0; then
echo
echo "==> PHASE 0 GATE: grx-smi on a real $DRIVER device"
"$BUILD/grx-smi"
fi

if gate_wanted unit; then
echo "==> unit tests on a real $DRIVER device"
# test_launch is excluded on purpose: it builds modules in the mock driver's
# own image format, which the real loader has no reason to accept. Testing
# launch for real needs a .vxbin, which needs the device toolchain.
for t in test_device_props test_memory test_stream_event; do
  $CXX $CXXFLAGS -I"$ROOT/tests/unit" -c "$ROOT/tests/unit/$t.cpp" -o "$BUILD/$t.o"
  $CXX "${OBJS[@]}" "$BUILD/$t.o" $LIBS -o "$BUILD/$t"
  printf -- "--- %s\n" "$t"
  "$BUILD/$t" | tail -3
done
fi

if gate_wanted e2e; then
echo
echo "==> end-to-end: a CUDA source, translated, compiled, linked, run on $DRIVER"
"$BUILD/grxify" "$ROOT/tests/conformance/portable_port.cu" \
  -o "$BUILD/portable_port.grx.cpp" 2>/dev/null
$CXX $CXXFLAGS -c "$BUILD/portable_port.grx.cpp" -o "$BUILD/portable_port.o"
$CXX "${OBJS[@]}" "$BUILD/portable_port.o" $LIBS -o "$BUILD/portable_port"
"$BUILD/portable_port"
fi

if gate_wanted phase1; then
echo
echo "==> PHASE 1 GATE: compile a kernel, run it, check the arithmetic"
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/tests/kernels/vecadd/kernel.cpp" -o "$BUILD/vecadd.vxbin"
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/vecadd" \
    -c "$ROOT/tests/kernels/vecadd/main.cpp" -o "$BUILD/vecadd_main.o"
  $CXX "${OBJS[@]}" "$BUILD/vecadd_main.o" $LIBS -o "$BUILD/vecadd"
  # Sizes chosen to cover the partial-warp path: 70 and 255 are not multiples
  # of the warp width, and 1 leaves all but one lane masked off.
  for n in 64 70 255 1; do
    "$BUILD/vecadd" "$BUILD/vecadd.vxbin" "$n" | tail -1
  done
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
  echo "         Install it with ci/install_toolchain.sh, then rebuild the"
  echo "         GRX-G100 kernel library: make -C <grxgpu>/build/sw/kernel"
fi
fi

if gate_wanted warp; then
echo
echo "==> WARP GATE: shuffle and vote against CUDA semantics"
if [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/tests/kernels/warp/kernel.cpp" -o "$BUILD/warp.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/warp" \
    -c "$ROOT/tests/kernels/warp/main.cpp" -o "$BUILD/warp_main.o"
  $CXX "${OBJS[@]}" "$BUILD/warp_main.o" $LIBS -o "$BUILD/warp_gate"
  rc=0
  "$BUILD/warp_gate" "$BUILD/warp.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
fi
fi

if gate_wanted cg; then
echo
echo "==> CG GATE: cooperative groups, up to and including the grid barrier"
# thread_block, thread_block_tile at two widths, coalesced_group inside a
# divergent branch, the cluster, and this_grid().sync() through a cooperative
# launch. Every reference is computed independently on the host.
#
# The grid barrier carries its own control: the same kernel with the barrier
# removed must get the answer WRONG. Block 0 stalls before publishing, so a
# block that does not wait reads the sentinel -- without that, both blocks
# would publish long before either read and the test would pass with or
# without a barrier.
if [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/tests/kernels/cg/kernel.cpp" -o "$BUILD/cg.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/cg" \
    -c "$ROOT/tests/kernels/cg/main.cpp" -o "$BUILD/cg_main.o"
  $CXX "${OBJS[@]}" "$BUILD/cg_main.o" $LIBS -o "$BUILD/cg_gate"
  rc=0
  "$BUILD/cg_gate" "$BUILD/cg.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
fi
fi

if gate_wanted prof; then
echo
echo "==> PROF GATE: a Perfetto trace, and counters that respond to the work"
# The phase 2 exit gate asks that grx-prof "produces a Perfetto trace a human
# can read". Readable is checked three ways: the file parses as a trace, the
# kernel slice carries the device cycle count, and the report states which of
# its numbers are host-clock -- a timeline whose axis lies about what it
# measures is not readable, it is misleading.
#
# The fourth check is the one that matters most. A profiler that emits numbers
# nobody has watched respond to their input is not measuring anything, so the
# same kernel runs at three sizes and the device cycle count has to climb. It
# is the same discipline the cycle gate applies to grx::cycle_probe.
if [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  [[ -f "$BUILD/vecadd.vxbin" ]] || \
    "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
      "$ROOT/tests/kernels/vecadd/kernel.cpp" -o "$BUILD/vecadd.vxbin" >/dev/null
  [[ -f "$BUILD/vecadd" ]] || {
    $CXX $CXXFLAGS -I"$ROOT/tests/kernels/vecadd" \
      -c "$ROOT/tests/kernels/vecadd/main.cpp" -o "$BUILD/vecadd_main.o"
    $CXX "${OBJS[@]}" "$BUILD/vecadd_main.o" $LIBS -o "$BUILD/vecadd"; }

  for n in 256 1024 4096; do
    "$BUILD/grx-prof" --out "$BUILD/prof_$n.json" -- \
      "$BUILD/vecadd" "$BUILD/vecadd.vxbin" "$n" > "$BUILD/prof_$n.log" 2>&1 || {
        echo "  FAIL  grx-prof failed at n=$n"; cat "$BUILD/prof_$n.log"; exit 1; }
  done

  python3 - "$BUILD" <<'PY' || exit 1
import json, sys, os
build = sys.argv[1]
cycles = {}
for n in (256, 1024, 4096):
    with open(os.path.join(build, f"prof_{n}.json")) as f:
        trace = json.load(f)
    events = trace["traceEvents"]
    slices = [e for e in events if e.get("ph") == "X"]
    launches = [e for e in slices if e.get("cat") == "launch"]
    if not launches:
        print(f"  FAIL  n={n}: the trace has no kernel slice"); sys.exit(1)
    k = launches[0]
    if k.get("dur", 0) <= 0:
        print(f"  FAIL  n={n}: the kernel slice has no duration"); sys.exit(1)
    c = k.get("args", {}).get("device.cycles")
    if not c:
        print(f"  FAIL  n={n}: the kernel slice carries no device cycle count")
        sys.exit(1)
    if not any(e.get("ph") == "M" and e.get("name") == "process_name"
               for e in events):
        print(f"  FAIL  n={n}: the trace names no process"); sys.exit(1)
    cycles[n] = c
print("  ok    trace parses, kernel slice carries device cycles  " +
      " ".join(f"n={n}:{c}" for n, c in cycles.items()))
if not (cycles[256] < cycles[1024] < cycles[4096]):
    print("  FAIL  device cycles do not climb with the work"); sys.exit(1)

# THE SLOPE, NOT THE RATIO.
#
# This used to require cycles[1024]/cycles[256] to land in 2-5x. That band was
# calibrated to a 4-warp core and stopped being true the moment the device
# configuration changed: on a 16-warp core the same measurement reads 1.52x,
# because a launch costs thousands of cycles whatever the grid is and the extra
# work is absorbed by parallelism. Nothing was wrong -- the check was
# configuration-specific and said so only by failing.
#
# What has to hold on ANY configuration is that the MARGINAL cost of an element
# is positive and roughly stable. A fixed launch overhead cancels out of a
# difference, so this is the same claim -- the counter responds to the work --
# without a constant tuned to one machine.
m1 = (cycles[1024] - cycles[256]) / (1024 - 256)
m2 = (cycles[4096] - cycles[1024]) / (4096 - 1024)
if m1 <= 0 or m2 <= 0:
    print(f"  FAIL  marginal cycles per element is not positive "
          f"({m1:.2f}, {m2:.2f})")
    sys.exit(1)
if not (0.33 <= m2 / m1 <= 3.0):
    print(f"  FAIL  marginal cycles per element moved {m2 / m1:.2f}x between "
          f"the two intervals ({m1:.2f} then {m2:.2f}); an unblocked vecadd "
          f"should cost about the same per element at every size")
    sys.exit(1)
print(f"  ok    marginal cost per element is stable: "
      f"{m1:.2f} then {m2:.2f} cycles")
PY

  for want in "host clock" "where the cycles went" "Occupancy the dispatcher"; do
    grep -q "$want" "$BUILD/prof_4096.log" || {
      echo "  FAIL  the report never says \"$want\""; exit 1; }
  done
  echo "  ok    the report separates device cycles from the host clock"

  # A program that never reaches the GRXCP runtime must be reported as
  # unprofiled, not as a program that did nothing interesting.
  if "$BUILD/grx-prof" --no-trace -- /bin/true > "$BUILD/prof_none.log" 2>&1; then
    echo "  FAIL  reported success for a run it never profiled"
    cat "$BUILD/prof_none.log"; exit 1
  fi
  grep -q "not in profiling mode" "$BUILD/prof_none.log" || {
    echo "  FAIL  no warning that nothing was profiled"
    cat "$BUILD/prof_none.log"; exit 1; }
  echo "  ok    an unprofiled run is reported as unprofiled"
fi
fi

if gate_wanted sanitize; then
echo
echo "==> SANITIZE GATE: planted memory bugs, found and located to the line"
# The phase 2 exit gate asks that grx-sanitize "detects a deliberately planted
# out-of-bounds write and reports the source line". Four planted bugs, each
# checked for the exact line it lives on -- and, because a detector that never
# fires would pass a test that only looks for failures, two controls: the same
# kernel with the bug removed must come back clean, and the same bug in an
# UNINSTRUMENTED build must be reported as unchecked rather than as clean.
if [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  SAN_SRC="$ROOT/tests/kernels/sanitize/kernel.cpp"
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" --sanitize \
    "$SAN_SRC" -o "$BUILD/sanitize.vxbin" >/dev/null
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$SAN_SRC" -o "$BUILD/sanitize_plain.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/sanitize" \
    -c "$ROOT/tests/kernels/sanitize/main.cpp" -o "$BUILD/sanitize_main.o"
  $CXX "${OBJS[@]}" "$BUILD/sanitize_main.o" $LIBS -o "$BUILD/test_sanitize"
  export TOOLDIR   # how grx-sanitize finds llvm-symbolizer

  # Line numbers come from the source, not from this script: a marker comment
  # is a thing an editor moves along with the code, and a hard-coded 31 is not.
  san_line() { grep -n "PLANTED: $1" "$SAN_SRC" | head -1 | cut -d: -f1; }

  san_expect() {   # scenario, marker text
    local sc="$1" want; want="$(san_line "$2")"
    local log="$BUILD/san_$sc.log"
    if "$BUILD/grx-sanitize" -- "$BUILD/test_sanitize" \
         "$BUILD/sanitize.vxbin" "$sc" >"$log" 2>&1; then
      echo "  FAIL  $sc: grx-sanitize found nothing"; cat "$log"; exit 1
    fi
    if ! grep -q "kernel.cpp:$want:" "$log"; then
      echo "  FAIL  $sc: no finding at kernel.cpp:$want"; cat "$log"; exit 1
    fi
    printf '  ok    %-16s located at kernel.cpp:%s\n' "$sc" "$want"
  }

  san_expect oob-write      "one past the end"
  san_expect oob-read       "before the start"
  san_expect use-after-free "buffer already freed"
  san_expect oob-shared     "past sharedMem"

  # Control 1: the same program, the same allocator, no planted bug.
  if ! "$BUILD/grx-sanitize" -- "$BUILD/test_sanitize" \
         "$BUILD/sanitize.vxbin" clean >"$BUILD/san_clean.log" 2>&1; then
    echo "  FAIL  clean: findings in a correct kernel"
    cat "$BUILD/san_clean.log"; exit 1
  fi
  echo "  ok    clean            no findings"

  # Control 2: instrumentation actually matters. Without it the tool must say
  # the run was unchecked -- silence here would mean every unsanitized build
  # passes this gate forever.
  if "$BUILD/grx-sanitize" -- "$BUILD/test_sanitize" \
       "$BUILD/sanitize_plain.vxbin" oob-write >"$BUILD/san_plain.log" 2>&1; then
    echo "  FAIL  uninstrumented: reported success on an unchecked run"
    cat "$BUILD/san_plain.log"; exit 1
  fi
  if ! grep -q "no instrumentation" "$BUILD/san_plain.log"; then
    echo "  FAIL  uninstrumented: no warning that nothing was checked"
    cat "$BUILD/san_plain.log"; exit 1
  fi
  echo "  ok    uninstrumented   reported as unchecked, not as clean"
fi
fi

if gate_wanted tensor; then
echo
echo "==> TENSOR GATE: one WMMA tile, checked exactly against a CPU reference"
# Whether to run this is the runtime's call, not a guess from the config file:
# grx-smi reports what the device says it has, and grx_wmma.h refuses to compile
# for a device without a tensor unit, so attempting the build on one would be a
# hard error rather than a skip.
if ! "$BUILD/grx-smi" 2>/dev/null | grep -q 'capabilities.*tensor'; then
  skip_gate "SKIPPED: this device reports no tensor unit."
  echo "         Rebuild the sysroot with ci/build_sysroot.sh --configs"
  echo "         \"-DVX_CFG_EXT_TCU_ENABLE\" to exercise it."
elif [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/tests/kernels/wmma/kernel.cpp" -o "$BUILD/wmma.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/wmma" \
    -c "$ROOT/tests/kernels/wmma/main.cpp" -o "$BUILD/wmma_main.o"
  $CXX "${OBJS[@]}" "$BUILD/wmma_main.o" $LIBS -o "$BUILD/wmma_gate"
  rc=0
  "$BUILD/wmma_gate" "$BUILD/wmma.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
fi
fi

if gate_wanted tensor_second_cta; then
echo
echo "==> WATCH: is the tensor unit still deadlocking on a second CTA"
# A watch, not a gate: the defect is upstream, the workaround is in place, and
# what CI has to do is notice the day it is fixed. It runs the launch in a
# child process under a timeout, so a deadlock costs a minute rather than the
# whole run.
if "$BUILD/grx-smi" 2>/dev/null | grep -q 'capabilities.*tensor' &&
   [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/tests/repro/tcu_multi_cta/kernel.cpp" -o "$BUILD/tcu_repro.vxbin" \
    >/dev/null
  $CXX $CXXFLAGS -c "$ROOT/tests/repro/tcu_multi_cta/main.cpp" \
    -o "$BUILD/tcu_repro_main.o"
  $CXX "${OBJS[@]}" "$BUILD/tcu_repro_main.o" $LIBS -o "$BUILD/tcu_repro"
  "$BUILD/tcu_repro" "$BUILD/tcu_repro.vxbin" || true
else
  skip_gate "SKIPPED: no tensor unit or no device toolchain."
fi
fi

if gate_wanted streams_overlap; then
echo
echo "==> WATCH: do two streams overlap yet"
# The whole of phase 5 is gated on "the driver serializes launches", which was a
# sentence in src/runtime/stream.cpp that nobody had re-checked. This measures
# it: two kernels rendezvous through a device global, one per stream, and a
# mid-spin sighting is the only thing that proves overlap. A watch, not a gate --
# it exits 0 either way. Read the message.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    -I "$ROOT/include" "$ROOT/tests/repro/stream_overlap/kernel.cpp" \
    -o "$BUILD/stream_overlap.vxbin" >/dev/null
  $CXX $CXXFLAGS -c "$ROOT/tests/repro/stream_overlap/main.cpp" \
    -o "$BUILD/stream_overlap_main.o"
  $CXX "${OBJS[@]}" "$BUILD/stream_overlap_main.o" $LIBS -o "$BUILD/stream_overlap"
  # The two controls inside it DO gate: if the rendezvous or the detector is
  # broken, the answer means nothing and it exits non-zero.
  rc=0
  "$BUILD/stream_overlap" "$BUILD/stream_overlap.vxbin" 5000 6 || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted barrier; then
echo
echo "==> BARRIER GATE: is __syncthreads() still surviving divergence"
# Half gate, half watch. guarded_good is GRXCP's convergent __syncthreads() and
# MUST pass -- a failure there is our regression. guarded_bad is upstream's bare
# vx_barrier and is expected to deadlock; it runs in a child under a timeout so
# CI notices the day the toolchain stops duplicating it.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    -I "$ROOT/include" \
    "$ROOT/tests/repro/barrier_duplication/kernel.cpp" \
    -o "$BUILD/barrier_repro.vxbin" >/dev/null
  $CXX $CXXFLAGS -c "$ROOT/tests/repro/barrier_duplication/main.cpp" \
    -o "$BUILD/barrier_repro_main.o"
  $CXX "${OBJS[@]}" "$BUILD/barrier_repro_main.o" $LIBS -o "$BUILD/barrier_repro"
  rc=0
  "$BUILD/barrier_repro" "$BUILD/barrier_repro.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted cycles; then
echo
echo "==> CYCLE GATE: does the device cycle probe measure work"
if [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/tests/kernels/cycles/kernel.cpp" -o "$BUILD/cycles.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/cycles" \
    -c "$ROOT/tests/kernels/cycles/main.cpp" -o "$BUILD/cycles_main.o"
  $CXX "${OBJS[@]}" "$BUILD/cycles_main.o" $LIBS -o "$BUILD/cycles_gate"
  rc=0
  "$BUILD/cycles_gate" "$BUILD/cycles.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
fi
fi

if gate_wanted dxa; then
echo
echo "==> DXA GATE: an asynchronous tile copy, checked element for element"
if ! "$BUILD/grx-smi" 2>/dev/null | grep -q 'capabilities.*async-copy'; then
  skip_gate "SKIPPED: this device reports no DMA engine."
  echo "         Rebuild the sysroot with ci/build_sysroot.sh --configs"
  echo "         \"-DVX_CFG_EXT_DXA_ENABLE\" to exercise it."
elif [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/tests/kernels/dxa/kernel.cpp" -o "$BUILD/dxa.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/dxa" \
    -c "$ROOT/tests/kernels/dxa/main.cpp" -o "$BUILD/dxa_main.o"
  $CXX "${OBJS[@]}" "$BUILD/dxa_main.o" $LIBS -o "$BUILD/dxa_gate"
  rc=0
  "$BUILD/dxa_gate" "$BUILD/dxa.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
fi
fi

if gate_wanted texture; then
echo
echo "==> TEXTURE GATE: grx::tex2D against PyTorch's grid_sample"
# Phase 6's grx::tex<>, and it samples in SOFTWARE -- the TEX units are driven
# by the graphics path and unreachable from compute (cuda_mapping.md 7.8). What
# is gated here is the arithmetic and the honesty flag, never the hardware.
#
# PyTorch rather than a reference of our own: a sampler is almost entirely
# convention -- where a texel centre sits, which way floor rounds a negative
# coordinate -- and a reference written from the same reasoning as the
# implementation agrees with it whether or not either is right. grid_sample
# with align_corners=False is exactly CUDA's convention and three of its
# padding modes are three of our four address modes. WRAP has no equivalent and
# is checked against a from-specification reference instead, labelled as the
# weaker check it is.
if [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
elif [[ ! -f "$ROOT/tests/kernels/texture/texture_ref.bin" ]]; then
  skip_gate "SKIPPED: no reference. Run tests/kernels/texture/texture_ref.py"
  echo "         (needs PyTorch) to regenerate it."
else
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/tests/kernels/texture/kernel.cpp" -o "$BUILD/texture.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/texture" \
    -c "$ROOT/tests/kernels/texture/main.cpp" -o "$BUILD/texture_main.o"
  $CXX "${OBJS[@]}" "$BUILD/texture_main.o" $LIBS -o "$BUILD/texture_gate"
  rc=0
  "$BUILD/texture_gate" "$BUILD/texture.vxbin" \
        "$ROOT/tests/kernels/texture/texture_ref.bin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
fi
fi

if gate_wanted grxblas_build; then
echo
echo "==> grxBLAS: library builds"
$CXX $CXXFLAGS -c "$ROOT/src/libs/grxblas/grxblas.cpp" -o "$BUILD/grxblas.o"
fi

if gate_wanted grxblas; then
echo "==> GRXBLAS GATES: level 1, level 2, sgemm and GemmEx vs a CPU reference"
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  # One module with every kernel. Each .vxbin links at the same load address,
  # so two of them cannot be resident at once and a library that needs both
  # sgemm and GemmEx has to ship them together. See kernels/all.cpp.
  if "$BUILD/grx-smi" 2>/dev/null | grep -q 'capabilities.*tensor'; then
    KSRC="$ROOT/src/libs/grxblas/kernels/all.cpp"
  else
    echo "    (no tensor unit: building the scalar-only module)"
    KSRC="$ROOT/src/libs/grxblas/kernels/sgemm.cpp"
  fi
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$KSRC" -o "$BUILD/grxblas_kernels.vxbin" >/dev/null

  for t in test_grxblas test_grxblas_l12 test_grxblas_ex; do
    $CXX $CXXFLAGS -I"$ROOT/tests/unit" -c "$ROOT/tests/libs/$t.cpp" \
      -o "$BUILD/$t.o"
    $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/$t.o" $LIBS -o "$BUILD/$t"
    printf -- "--- %s\n" "$t"
    rc=0
    "$BUILD/$t" || rc=$?
    [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
  done
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted wakeword; then
echo
echo "==> WAKE-WORD M2: fp16 DS-CNN, im2col + GemmEx + SIMT depthwise"
# The kit's gate (docs/designs/wake_word_kit.md): standard and pointwise
# convolutions are im2col then grxblasGemmEx with fp16 A and B and fp32 C; the
# depthwise layers are the kit's own SIMT kernel. The module goes in slot 1
# because grxBLAS's image is at slot 0 and two images cannot share a base.
#
# The test writes build-real/wake-word-m2: E2 accuracy and E3 latency. Its
# latency is SIMX HOST WALL-CLOCK and says so; G2 still needs the board.
if [[ "${GRXCP_RUN_M2:-0}" != "1" ]]; then
  skip_gate "SKIPPED: set GRXCP_RUN_M2=1; simx takes tens of minutes for the accuracy split."
elif ! "$BUILD/grx-smi" 2>/dev/null | grep -q 'capabilities.*tensor'; then
  skip_gate "SKIPPED: this device reports no tensor unit."
elif [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" --slot 1 \
    "$ROOT/tests/libs/wake_word_m2_kernels.cpp" \
    -o "$BUILD/wake_word_m2_kernels.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/unit" -c "$ROOT/tests/libs/test_wake_word_m2.cpp" \
    -o "$BUILD/test_wake_word_m2.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/test_wake_word_m2.o" $LIBS \
    -o "$BUILD/test_wake_word_m2"
  # The host reference must not depend on compiler contraction: --reference-only
  # computes it without a device, so a second build with -ffp-contract=off is a
  # cheap guard against a future source change that makes the number build-
  # dependent. The 4-quanta bound is a kernel bound and does not move.
  $CXX $CXXFLAGS -ffp-contract=off -I"$ROOT/tests/unit" \
    -c "$ROOT/tests/libs/test_wake_word_m2.cpp" \
    -o "$BUILD/test_wake_word_m2_nocontract.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/test_wake_word_m2_nocontract.o" $LIBS \
    -o "$BUILD/test_wake_word_m2_nocontract"
  ref_default="$("$BUILD/test_wake_word_m2" --reference-only 2>/dev/null | tail -1)"
  ref_off="$("$BUILD/test_wake_word_m2_nocontract" --reference-only 2>/dev/null | tail -1)"
  if [[ "$ref_default" != "$ref_off" ]]; then
    echo "FAIL: the host fp16 reference depends on FMA contraction" >&2
    printf '  default: %s\n  off:     %s\n' "$ref_default" "$ref_off" >&2
    exit 1
  fi
  echo "reference-only agrees with and without FMA contraction"
  rc=0
  WAKE_WORD_M2_MODULE="$BUILD/wake_word_m2_kernels.vxbin" \
    "$BUILD/test_wake_word_m2" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
fi
fi

if gate_wanted sgemm_rb; then
echo
echo "==> SGEMM_RB GATE: the register-blocked kernel against the reference one"
# The tuned sgemm is a SEPARATE entry point, not an edit of the reference, and
# that is what lets the reference be its oracle: both kernels run on the device
# over the same operands and must agree BIT FOR BIT. sgemm_rb changes which
# thread computes which output and how often B is loaded; it does not change the
# order of the accumulation, so == is the right comparison and there is no
# tolerance to hide in.
#
# Nine shapes x four transpose combinations, concentrated on the tail where the
# blocked kernel clamps rows it must discard. Its last section perturbs an input
# and requires the output to change, without which everything above would pass
# just as happily if both runs were the same kernel.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -I"$ROOT/tests/unit" -c "$ROOT/tests/libs/test_grxblas_rb.cpp" \
    -o "$BUILD/test_grxblas_rb.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/test_grxblas_rb.o" $LIBS \
    -o "$BUILD/test_grxblas_rb"
  rc=0
  "$BUILD/test_grxblas_rb" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted grxdnn; then
echo
echo "==> grxDNN GATE: softmax and layer norm vs a CPU reference"
# Row-wise reductions, one warp per row, checked against a host reference on
# five shapes -- including rows shorter than a warp, rows longer than one, and a
# padded leading dimension. Two of the cases carry their own controls: a row
# that overflows the naive softmax, and a row whose mean is large next to its
# spread, which the one-pass variance identity gets wrong. Both controls are
# themselves checked to fail on the naive form, because a control that passes
# either way is decoration.
#
# The kernels come from the COMBINED image, which is also what the cross-library
# gate below needs, so it is built once here.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -c "$ROOT/src/libs/grxdnn/grxdnn.cpp" -o "$BUILD/grxdnn.o"
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    "$ROOT/src/libs/kernels_all.cpp" -o "$BUILD/grxlibs_kernels.vxbin" >/dev/null

  $CXX $CXXFLAGS -I"$ROOT/tests/unit" -c "$ROOT/tests/libs/test_grxdnn.cpp" \
    -o "$BUILD/test_grxdnn.o"
  # grxblas.o too: grxdnnAttentionForward calls grxBLAS, so libgrxdnn does not
  # link on its own any more. The grxBLAS gate above built it.
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/grxdnn.o" "$BUILD/test_grxdnn.o" \
    $LIBS -o "$BUILD/test_grxdnn"
  rc=0
  "$BUILD/test_grxdnn" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted ising; then
echo
echo "==> ISING GATE: SIMT and tensor paths, bitwise against the CPU"
if [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
else
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" --slot 1 \
    "$ROOT/tests/kernels/ising/kernel.cpp" -o "$BUILD/ising.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/tests/kernels/ising" \
    -c "$ROOT/tests/kernels/ising/main.cpp" -o "$BUILD/ising_main.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/ising_main.o" $LIBS \
    -o "$BUILD/ising_gate"
  rc=0
  "$BUILD/ising_gate" "$BUILD/ising.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
fi
fi

if gate_wanted gelu; then
echo
echo "==> GELU GATE: two forms vs PyTorch, batched bias bitwise vs the CPU"
# The device build is -nostdlib, so grxDNN carries its own exp and builds erf
# and tanh on it. GELU is the only op that uses them, which makes this the only
# place their error is visible -- so the gate PRINTS what it measures and the
# figures in kernels/elementwise.cpp are a record of that rather than a
# quotation from a table. This library has been wrong about exactly that before
# (dev_rsqrt, "about 2e-6" for something that is 1.7e-3).
#
# The batched bias is checked here too, against a CPU reference and BITWISE.
# It is one float add per element, so there is no accumulation order to excuse
# a tolerance. The cases cover the QKV head layout, padded leading dimensions,
# batch gaps, in-place output, a broadcast bias, and the probe capacity that
# the shared kernel's grid.y launch needs.
#
# The two GELU forms are different functions, 4.73e-04 apart, and a model
# expects the one it was trained with. The gate checks both AND checks that the
# device produces measurably different answers for them, without which a run
# that passed both would mean the mode argument was being ignored.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -I"$ROOT/tests/unit" -c "$ROOT/tests/libs/test_grxdnn_gelu.cpp" \
    -o "$BUILD/test_grxdnn_gelu.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/grxdnn.o" \
    "$BUILD/test_grxdnn_gelu.o" $LIBS -o "$BUILD/test_grxdnn_gelu"
  rc=0
  "$BUILD/test_grxdnn_gelu" "$ROOT/tests/libs/gelu_ref.bin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted attention_lib; then
echo
echo "==> ATTENTION GATE: grxdnnAttentionForward against PyTorch"
# The last quarter of the phase 6 exit gate. Attention is where grxDNN's
# ROW-major convention meets grxBLAS's COLUMN-major one -- twice, once
# transposed -- so it is almost entirely index bookkeeping, and a reference
# written from the same reasoning as the implementation would agree with it
# whether or not either was right.
#
# The expected values therefore come from torch.nn.functional.scaled_dot_
# product_attention, in float64, generated by tests/libs/attention_ref.py and
# checked in as attention_ref.bin so this gate needs neither Python nor torch.
# That script also simulates the exact grxblasSgemm calls this makes, on flat
# memory, and refuses to write the vectors unless the simulation reproduces
# torch to 1e-12 -- so the layout algebra is settled before a device sees it.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -I"$ROOT/tests/unit" -c "$ROOT/tests/libs/test_grxdnn_attn.cpp" \
    -o "$BUILD/test_grxdnn_attn.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/grxdnn.o" \
    "$BUILD/test_grxdnn_attn.o" $LIBS -o "$BUILD/test_grxdnn_attn"
  rc=0
  "$BUILD/test_grxdnn_attn" "$ROOT/tests/libs/attention_ref.bin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted phase6; then
echo
echo "==> PHASE 6 EXIT GATE: a transformer block, end to end, against PyTorch"
# The gate the phase is named for: attention + GEMM + layernorm + softmax, run
# as a whole pre-norm transformer block and compared to a PyTorch block.
#
# Every op in it is already gated on its own. What no single-op gate can see is
# whether four correct ops COMPOSED are still correct -- each fixes its own
# layout convention and checks it in isolation, and composing them means a
# transposed or mis-strided hand-off between two correct kernels, which produces
# plausible numbers nothing upstream would catch.
#
# Stage by stage, stopping at the first disagreement, so a failure names the op
# rather than reporting that a ten-stage block is wrong somewhere.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -I"$ROOT/tests/unit" -I"$ROOT/src/runtime" \
    -c "$ROOT/tests/libs/test_grxdnn_block.cpp" \
    -o "$BUILD/test_grxdnn_block.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/grxdnn.o" \
    "$BUILD/test_grxdnn_block.o" $LIBS -o "$BUILD/test_grxdnn_block"
  rc=0
  "$BUILD/test_grxdnn_block" "$ROOT/tests/libs/block_ref.bin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted graph_fusion; then
echo
echo "==> GRAPH FUSION PROTOTYPE: batched QKV bias, bias+GELU, mask+softmax"
# The block graph is built once, then a fusion pass rewrites it. The same
# block_ref.bin shapes check the fused path bit for bit against the unfused
# block and against PyTorch, and probe each launch to measure the launch count,
# span sum and (where MCYCLE restarts per launch) the launch preamble.
#
# The batched QKV bias is grxDNN's shared-image dnn_add_bias_batched, called
# through grxdnnAddBiasBatchedForward. Only bias+GELU and causal mask+softmax
# remain prototype kernels in the slot-1 module.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" --slot 1 \
    "$ROOT/tests/graph/block_fusion_kernels.cpp" \
    -o "$BUILD/block_fusion_kernels.vxbin" >/dev/null
  $CXX $CXXFLAGS -I"$ROOT/src/runtime" -I"$ROOT/tests/graph" \
    -c "$ROOT/tests/graph/block_fusion.cpp" -o "$BUILD/block_fusion.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/grxdnn.o" \
    "$BUILD/block_fusion.o" $LIBS -o "$BUILD/block_fusion"
  rc=0
  "$BUILD/block_fusion" "$ROOT/tests/libs/block_ref.bin" \
    "$BUILD/block_fusion_kernels.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted sgemm_crossover; then
echo
echo "==> SGEMM CROSSOVER GATE: is the kernel-selection rule still right"
# The rule that decides between the naive sgemm and the register-blocked one
# used to be `k >= 16 || ceil(m/RM) >= warpSize`, fitted to five points from the
# block profile, and the roadmap called it provisional in as many words. Swept
# properly -- 66 shapes across m, n and k, both kernels over the same operands --
# it was wrong on 19 of them, including three where it picked the SLOWER kernel.
#
# What replaced it is `m*n*batch >= 2 * resident threads`, which explains all 66
# with no exceptions and in which k does not appear at all. It was shipped,
# reverted on a block measurement that turned out to be broken, and shipped
# again once that was fixed -- see the BLOCK SGEMM IN SITU gate below, which
# prices the same decision inside the workload rather than beside it.
#
# This gate re-measures the sweep and fails if the rule picks the slower kernel
# anywhere, or declines a faster one.
#
# 21 seconds, measured.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -c "$ROOT/tests/bench/sgemm_sweep.cpp" -o "$BUILD/sgemm_sweep.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/sgemm_sweep.o" $LIBS \
    -o "$BUILD/sgemm_sweep"
  rc=0
  "$BUILD/sgemm_sweep" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted block_cycles; then
echo
echo "==> BLOCK CYCLES: where a transformer block's cycles actually go"
# A REPORT, not a gate -- except its last section, which is a gate and the only
# reason the rest is worth reading: the block runs at two sequence lengths and
# attention's SHARE must grow, because its scores matrix is seqLen squared while
# every other stage is linear. "The total went up" would be satisfied by almost
# anything; that differential would not.
#
# Running it is what found that every grxDNN kernel constructed a cycle_probe
# and never reached finish(), so the instrumentation recorded nothing and said
# nothing. grx::cycle_probe now finishes itself in its destructor.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -I"$ROOT/src/runtime" -c "$ROOT/tests/bench/block_cycles.cpp" \
    -o "$BUILD/block_cycles.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/grxdnn.o" \
    "$BUILD/block_cycles.o" $LIBS -o "$BUILD/block_cycles"
  rc=0
  "$BUILD/block_cycles" --out "$BUILD/perf_block_rb.json" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc

  # The same block with the register-blocked sgemm forced off. This is the ONLY
  # bench run added for the baselines rather than reused from a step that was
  # already here, and it earns its minutes twice over: it is what pins the
  # register-blocking speedup to a measured pair instead of a remembered
  # figure, and it is the control that proves the kernel selection does
  # anything at all -- sgemm_rb is an optional symbol lookup and falls back
  # silently, so two labels over identical cycles is a live failure mode.
  echo "--- the same block with GRXBLAS_SGEMM_NAIVE=1, for the pair"
  rc=0
  GRXBLAS_SGEMM_NAIVE=1 "$BUILD/block_cycles" \
    --out "$BUILD/perf_block_naive.json" > "$BUILD/block_naive.log" 2>&1 || rc=$?
  if [[ $rc -ne 0 && $rc -ne 77 ]]; then
    tail -5 "$BUILD/block_naive.log" | sed 's/^/        /'
    exit $rc
  fi
  grep -E "TOTAL" "$BUILD/block_naive.log" | sed 's/^/     /' || true
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted block_sgemm; then
echo
echo "==> BLOCK SGEMM IN SITU: is the kernel rule right where the GEMMs live"
# The sweep above measures GEMMs ALONE. This measures the same decision in the
# transformer block, one call at a time: flip exactly one of the block's sgemm
# calls to the other kernel, run the whole block again, and price the
# difference. Nothing else moves, so what it costs is what that stage's kernel
# choice costs.
#
# It is here because the two questions were once answered differently and the
# difference was believed. The sweep said blocking wins at attention's 8x8x8
# batch-2 shape by 1.39x; the block profile said shipping that cost 3766 cycles;
# the rule that loses in isolation was kept. The block profile was wrong --
# attention's four launches were being spanned on four clocks that each restart
# at zero -- and measured per launch, flipping those two calls SAVES 5990 cycles
# on a 259043-cycle block.
#
# The gate: no single flip may make the block faster. A saving means the rule
# runs the slower kernel there -- it declined a win -- and that fails the run,
# matching the isolated sweep's rule_wrong_missed. That is the error worth
# gating: picking a loss leaves a program slower than it was before the tuned
# kernel existed. Reported and not gated: flips that moved nothing,
# alternatives that were not reachable, and calls outside every measured
# stage -- none of them says whether a kernel choice cost anything.
#
# 112 seconds, measured: 19 runs of the block bench.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" && -x "$BUILD/block_cycles" ]]; then
  rc=0
  python3 "$ROOT/ci/sweep_block_sgemm.py" --bin "$BUILD/block_cycles" \
        --json "$BUILD/block_sgemm_flips.json" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path>, a device toolchain in $TOOLDIR,"
  echo "         and the block bench the section above builds."
fi
fi

if gate_wanted cross_library; then
echo
echo "==> CROSS-LIBRARY GATE: grxBLAS and grxDNN in one process"
# The claim: a program can call two GRXCP libraries and both find their kernels.
# It is not free at ONE address. The loader maps an image at the min_vma its
# header carries and never relocates, so two images need two address ranges
# (cuda_mapping.md 7.13). The two libraries do not know about each other -- each
# just calls grxModuleLoad -- and neither chooses a base, so both would land at
# slot 0 and the second would be refused. The combined image is how they share
# one.
#
# Run TWICE, because passing once only shows that something works:
#
#   POSITIVE  the combined image, where both libraries must succeed, the numbers
#             must be right on both sides of the other library's call, and both
#             must report the SAME file.
#   NEGATIVE  two per-library images built into slot 0 on purpose, so they
#             collide, where the run MUST fail with an address overlap. The base
#             is the only thing under test: the same two images at different
#             slots are the configuration the gate below proves works.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -I"$ROOT/tests/unit" \
    -c "$ROOT/tests/libs/test_libs_together.cpp" -o "$BUILD/test_libs_together.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/grxdnn.o" \
    "$BUILD/test_libs_together.o" $LIBS -o "$BUILD/test_libs_together"

  echo "--- positive: one shared image"
  # The skip-on-77 idiom in this file is `rc=0; cmd || rc=$?`, never
  # `if ! cmd; then rc=$?`. In that branch $? is the status of the NEGATION, so
  # it reads 0 and the test exits 0 on what was a failure -- which also skipped
  # every gate after it. Every gate below uses the capture form for that reason.
  rc=0
  "$BUILD/test_libs_together" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc

  echo "--- negative control: two per-library images at ONE base, must NOT work"
  split="$BUILD/split_images"
  rm -rf "$split"; mkdir -p "$split"
  # --slot 0 is the collision, written out rather than inherited: grxblas's
  # image above was built with no --slot, which is also slot 0. Two images that
  # differ in bytes but not in address cannot both be mapped.
  "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    --slot 0 "$ROOT/src/libs/grxdnn/kernels/all.cpp" \
    -o "$split/grxdnn_kernels.vxbin" >/dev/null
  cp "$BUILD/grxblas_kernels.vxbin" "$split/"
  # No grxlibs_kernels.vxbin here on purpose; that absence IS the control.
  if GRXBLAS_KERNEL_PATH="$split" GRXDNN_KERNEL_PATH="$split" \
     "$BUILD/test_libs_together" > "$split/control.log" 2>&1; then
    echo "FAIL  two images at one base both loaded, so the positive result above"
    echo "      is not evidence for the shared image. Either the loader learned"
    echo "      to relocate -- in which case say so in cuda_mapping.md 7.13 and"
    echo "      rebuild this control around what it does now -- or the second"
    echo "      grxModuleLoad is not happening at all."
    tail -12 "$split/control.log" | sed 's/^/        /'
    exit 1
  elif grep -q "address range overlaps" "$split/control.log"; then
    echo "  ok    refused with an address overlap, which is the stated cause"
  else
    echo "FAIL  the control failed, but not for the reason this gate claims."
    echo "      Expected an address overlap from the second grxModuleLoad."
    tail -12 "$split/control.log" | sed 's/^/        /'
    exit 1
  fi

  echo
  echo "==> TWO-MODULE GATE: one kernel, two images, two bases (7.13, Z1)"
  # cuda_mapping.md 7.13 and Z1 of docs/designs/zluda_investigation_plan.md.
  # The positive this gate exists for: two images of one kernel, linked into
  # different slots, both resident in one process and launched interleaved.
  #
  # The two builds differ by a constant, because two images of the same code
  # would produce the same numbers and a test that loaded the wrong one -- or
  # lost the first to the second's load -- would pass on correct-looking
  # arithmetic. With different constants the numbers name the image that ran.
  #
  # The negative below is the same binary with the same two builds at ONE base,
  # so the only thing that differs between the two runs is --slot. That is what
  # makes the positive evidence about bases rather than about anything else.
  $CXX $CXXFLAGS -c "$ROOT/tests/libs/test_two_modules.cpp" \
    -o "$BUILD/test_two_modules.o"
  $CXX "${OBJS[@]}" "$BUILD/test_two_modules.o" $LIBS \
    -o "$BUILD/test_two_modules"

  build_slotted() {   # <slot> <scale> <bias> <output>
    "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
      --slot "$1" -D "TWOMOD_SCALE=$2" -D "TWOMOD_BIAS=$3" \
      "$ROOT/tests/libs/two_modules_kernel.cpp" -o "$4" >/dev/null
  }
  build_slotted 0 2 0 "$BUILD/two_modules_a.vxbin"
  build_slotted 1 3 5 "$BUILD/two_modules_b.vxbin"

  echo "--- positive: slots 0 and 1, interleaved"
  # Skip on 77, same capture form as the gate above and for the same reason.
  rc=0
  "$BUILD/test_two_modules" "$BUILD/two_modules_a.vxbin" \
    "$BUILD/two_modules_b.vxbin" || rc=$?

  if [[ $rc -eq 77 ]]; then
    echo "  SKIPPED: no device, or the two images were not built"
  else
    [[ $rc -eq 0 ]] || exit $rc

    echo "--- negative control: both builds at slot 0, must NOT work"
    build_slotted 0 3 5 "$BUILD/two_modules_b_slot0.vxbin"
    collide="$BUILD/two_modules_collide.log"
    if "$BUILD/test_two_modules" "$BUILD/two_modules_a.vxbin" \
         "$BUILD/two_modules_b_slot0.vxbin" > "$collide" 2>&1; then
      echo "FAIL  two images at one base both loaded, so the positive above"
      echo "      proves nothing about bases. Either the loader learned to"
      echo "      relocate (say so in cuda_mapping.md 7.13 and rebuild this"
      echo "      control around what it does now) or the second load is not"
      echo "      happening."
      tail -12 "$collide" | sed 's/^/        /'
      exit 1
    elif grep -q "address range overlaps" "$collide"; then
      echo "  ok    refused with an address overlap, which is the stated cause"
    else
      echo "FAIL  refused, but not for the reason this gate claims."
      echo "      Expected an address overlap from the second grxModuleLoad."
      tail -12 "$collide" | sed 's/^/        /'
      exit 1
    fi
  fi
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted kernel_loops; then
echo
echo "==> KERNEL LOOP GATE: the shape of what actually shipped"
# Every large finding in the tuning work was visible in this disassembly first,
# and none of them was found by looking -- they were found by measuring a
# speedup, disbelieving it, and going to look. sgemm's k loop re-deciding a
# loop-invariant transpose (64 instructions for 8 multiply-adds, 18 of them
# conditional selects); sgemm_4x4 spilling seven slots; dnn_gelu carrying twelve
# vx_split on an elementwise kernel. One static property of the image would have
# shown all three.
#
# Exact integers against a baseline, no tolerance: the disassembly of a
# deterministic build is deterministic, and a moved number means the compiler
# produced different code -- worth a human look whichever way it went.
#
# The kernels that still spill or diverge are REPORTED and not gated. They are
# defects, they are named every run so they cannot go quiet, and a gate that
# turns red the day a defect is found stops the suite being usable.
#
# 2 seconds.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  python3 "$ROOT/ci/check_kernel_loops.py" \
    --vxbin "$BUILD/grxlibs_kernels.vxbin" \
    --objdump "$TOOLDIR/llvm-vortex/bin/llvm-objdump" || exit $?
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted phase3; then
echo
echo "==> PHASE 3 EXIT GATE: scalar against tensor, in device cycles"
# THIS GATE IS CURRENTLY RED, ON PURPOSE, and its failure is DEFERRED to the end
# of the run rather than stopping here.
#
# "GemmEx costs at most a fifth of sgemm per output element" was set when sgemm
# meant the one-thread-per-output reference. The SIMT kernel has since been
# beaten three times -- register blocking, the 2x2 micro-tile, and hoisting the
# transpose decision out of the k loop -- and is now 3.76x faster at these
# shapes, so the ratio fell from 5.62x to 2.65x with the tensor path completely
# unchanged (29.6 and 44.4 cycles per element either way). The
# threshold was NOT moved to match: AGENTS.md section 4 does not allow an
# assertion to be relaxed as a side effect of unrelated progress, and this is
# exactly that side effect. The bench prints the ratio against the reference
# kernel beside it so the cause is legible.
#
# Deferred rather than fatal for the reason the PERF BASELINE GATE is: a red
# gate that hides the twenty sections after it is worse than a red gate.
PHASE3_FAILED=0
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -c "$ROOT/tests/bench/gemm_cycles.cpp" -o "$BUILD/gemm_cycles.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/gemm_cycles.o" $LIBS \
    -o "$BUILD/sgemm_bench"
  rc=0
  "$BUILD/sgemm_bench" --out "$BUILD/perf_gemm.json" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || PHASE3_FAILED=1
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted sgemv; then
echo
echo "==> SGEMV COST: both traversals, in device cycles"
# The hot-loop census named sgemv the most expensive SHIPPING kernel per unit of
# float work in the image -- fifteen instructions and two loads for one
# multiply-add. That is a prediction. This is the measurement, and it is here so
# that the next person to change sgemv finds out in cycles rather than in
# instruction counts.
#
# Both traversals, never one: OP_N is one thread per output row and OP_T is one
# warp per output column with a cross-lane reduction. They cost differently and
# a change can help one and hurt the other.
#
# ~1 minute. Feeds the perf baseline gate below.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -c "$ROOT/tests/bench/gemv_cycles.cpp" -o "$BUILD/gemv_cycles.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/gemv_cycles.o" $LIBS \
    -o "$BUILD/sgemv_bench"
  rc=0
  "$BUILD/sgemv_bench" --out "$BUILD/perf_gemv.json" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted attention_stages; then
echo
echo "==> ATTENTION, ONE LAUNCH AT A TIME: what the largest stage is made of"
# block_cycles reports attention as ONE stage, because that is what a caller
# pays. It is also the largest stage in the block and the only one whose share
# GROWS with sequence length, so "work on attention" was the obvious next move
# and there was nothing to say which quarter of it to touch.
#
# Splitting it found softmax was HALF, at every length, rising to 53% at S=64 --
# and the hot-loop census ranks dnn_softmax near the BOTTOM of its table at 2.00
# instructions per float op. The rate was fine. There were simply a great many
# float ops, because the kernel computed its exponential twice per element.
#
# Every region is summarised against its OWN clock and maxLive is checked
# against occupancy, for the reason block_cycles does both: MCYCLE is not
# comparable across launches (7.25).
#
# ~2 minutes. Feeds the perf baseline gate below.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  $CXX $CXXFLAGS -c "$ROOT/tests/bench/attention_cycles.cpp" \
    -o "$BUILD/attention_cycles.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/grxdnn.o" \
    "$BUILD/attention_cycles.o" $LIBS -o "$BUILD/attention_bench"
  rc=0
  "$BUILD/attention_bench" --out "$BUILD/perf_attn.json" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc

  # Every sgemm tiling, on attention's two shapes, each checked against the
  # reference before its cycles are believed. This is the measurement that put
  # sgemm_2d_i in the rule and kept the 4x2 and 4x4 tiles OUT of it -- both are
  # slower here, at every shape, because they trade warps for arithmetic
  # density on a device that has warps to spare. The 2x2 row is sgemm_2d_i, the
  # kernel the rule selects at these divisible shapes; the general sgemm_2d is
  # recorded as 2d-g and is not the base.
  #
  # Run for its correctness assertions, which cover all six tilings, and for
  # the relation the perf gate now checks: no 4x2 or 4x4 tile may beat the 2x2
  # tile at any swept shape, and every recorded row must agree with the
  # reference. The bench still has no baseline -- its cycles are a comparison
  # between kernels, recorded in the roadmap, not a level to hold -- but its
  # document is required: the gate fails if this run does not write
  # perf_attn_tiles.json.
  $CXX $CXXFLAGS -c "$ROOT/tests/bench/attn_gemm_tiles.cpp" \
    -o "$BUILD/attn_gemm_tiles.o"
  $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$BUILD/attn_gemm_tiles.o" $LIBS \
    -o "$BUILD/attn_tiles_bench"
  rc=0
  "$BUILD/attn_tiles_bench" --out "$BUILD/perf_attn_tiles.json" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted perf; then
echo
echo "==> PERF BASELINE GATE: measured cycles against ci/perf/baselines/"
# AGENTS.md section 4 has always said a moved number means real cycles moved.
# Until now nothing compared any number to anything: the benches printed and a
# human was expected to remember last week's figure.
#
# It compares files rather than running anything -- the two bench steps above
# wrote them with --out, so what is gated here is exactly what was printed, and
# no bench runs twice to be checked. Tolerance is ZERO, because three
# consecutive runs of both benches were byte-identical and kernels_all.cpp
# rebuilds to a bit-identical .vxbin; a band would only hide small regressions.
#
# A red gate is not an invitation to regenerate. Root-cause it, or regenerate
# as a reviewed step so the baseline diff travels with the code that moved it.
#
# DEFERRED, for the reason the phase 3 gate above is. Every other step exits
# on the spot, and this one does not: a moved cycle count must not hide a
# CORRECTNESS regression in the gates below it. It is recorded and re-raised at
# the end of the script, so the run still fails and the contributor still sees
# everything that is wrong in one pass rather than one gate per run.
PERF_FAILED=0
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  python3 "$ROOT/ci/check_perf.py" --results "$BUILD" || PERF_FAILED=1
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
  echo "         The comparator's own logic is checked in tier 1, which needs"
  echo "         no device: ci/build_mock.sh runs check_perf.py --self-test."
fi
fi

if gate_wanted phase4; then
echo
echo "==> PHASE 4 GATE: grxcc compiles one file with <<<>>> and it runs"
# The claim under test is narrow and specific: a source file in the shape a
# CUDA programmer writes -- __global__ kernels and <<<>>> launches in the same
# translation unit, no module load, no .vxbin named anywhere -- goes in, and a
# working program comes out. The sample checks VALUES rather than return codes,
# because a mispacked argument blob is a wrong answer and not an error.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
    "$ROOT/tests/grxcc/vecadd.grx.cpp" \
    "${OBJS[@]}" $LIBS -o "$BUILD/grxcc_vecadd" >/dev/null
  rc=0
  "$BUILD/grxcc_vecadd" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc

  # The parser, separately from the arithmetic. A mis-lexed file fails by
  # generating mangled source rather than by computing the wrong number, so this
  # sample puts kernels at three scopes and surrounds them with decoys -- a
  # __global__ in a comment, a <<< in a string and in a raw string, a namespace
  # alias -- and then checks values so a kernel that never ran cannot pass.
  "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
    "$ROOT/tests/grxcc/scopes.grx.cpp" \
    "${OBJS[@]}" $LIBS -o "$BUILD/grxcc_scopes" >/dev/null
  rc=0
  "$BUILD/grxcc_scopes" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc

  # __launch_bounds__ and per-kernel register metadata, each against a control:
  # an unbounded twin that must accept the launch the bounded one refuses, and a
  # register-hungry kernel that must read higher than a trivial one. The .vxbin
  # argument lets it also confirm the -1 sentinel still appears where nothing
  # was measured.
  "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
    "$ROOT/tests/grxcc/attributes.grx.cpp" \
    "${OBJS[@]}" $LIBS -o "$BUILD/grxcc_attributes" >/dev/null
  rc=0
  "$BUILD/grxcc_attributes" "$BUILD/vecadd.vxbin" || rc=$?
  [[ $rc -eq 0 || $rc -eq 77 ]] || exit $rc

  # Negative controls: the driver must REJECT what it cannot compile correctly
  # rather than emitting something that silently does nothing. Each of these is
  # a construct grxcc's own documentation says it does not support, and a
  # documented limit that is not enforced is just a bug with a paragraph.
  negative_case() {
    local what="$1" body="$2"
    printf '%s\n' "$body" > "$BUILD/grxcc_negative.grx.cpp"
    if "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
         --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
         --emit-only "$BUILD/grxcc_negative.grx.cpp" \
         -o "$BUILD/grxcc_negative" >/dev/null 2>&1; then
      echo "FAILED: grxcc accepted $what."
      exit 1
    fi
    echo "ok    grxcc rejects $what"
  }

  negative_case "a launch of a name that is not a __global__" \
'#include <grx/grx.h>
void not_a_kernel(int);
int main() { not_a_kernel<<<1, 1>>>(0); return 0; }'

  negative_case "a templated kernel" \
'#include <grx/grx.h>
template <typename T> __global__ void k(T* p) { p[0] = T{}; }
int main() { return 0; }'

  negative_case "a kernel that is not at namespace scope" \
'#include <grx/grx.h>
struct S { __global__ static void k(float* p) { p[0] = 1.0f; } };
int main() { return 0; }'

  negative_case "two kernels sharing an unqualified name" \
'#include <grx/grx.h>
namespace a { __global__ void run(float* p) { p[0] = 1.0f; } }
namespace b { __global__ void run(float* p) { p[0] = 2.0f; } }
int main() { return 0; }'

  # The width controls, and the only ones that cannot use --emit-only: the
  # guard compares the host's `long` with the width of the image it has JUST
  # LINKED, so the device half has to be built before the refusal can exist.
  #
  # At rv32 the file must be refused BY THE DIAGNOSTIC, not merely exit
  # nonzero: a compiler that rejected it for an unrelated reason would pass an
  # exit-code check while the guard was gone. At rv64 a `long` is the host's
  # width, and the same file must still compile -- otherwise the guard is
  # refusing correct code, which is the failure it was written to avoid.
  device_xlen=64
  if ! readelf -h "$GRXGPU/build/sw/kernel/libvortex2.a" 2>/dev/null \
       | grep -q ELF64; then
    device_xlen=32
  fi
  rv32_width_case() {
    local what="$1" pattern="$2" body="$3" stem="$BUILD/grxcc_negative_$4"
    printf '%s\n' "$body" > "$stem.grx.cpp"
    rm -f "$stem"
    local rc=0
    "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
      --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
      "$stem.grx.cpp" "${OBJS[@]}" $LIBS -o "$stem" > "$stem.log" 2>&1 \
      || rc=$?
    if [[ $device_xlen -eq 32 ]]; then
      if [[ $rc -ne 1 ]]; then
        echo "FAILED: grxcc did not refuse $what at rv32 (exit $rc)."
        tail -3 "$stem.log" | sed 's/^/        /'
        exit 1
      fi
      if ! grep -qE "$pattern" "$stem.log"; then
        echo "FAILED: grxcc refused $what, but not with the expected diagnostic:"
        tail -3 "$stem.log" | sed 's/^/        /'
        exit 1
      fi
      if [[ -e "$stem" ]]; then
        echo "FAILED: grxcc refused $what and wrote a binary anyway."
        exit 1
      fi
      echo "ok    grxcc rejects $what at rv32, by name, with no binary"
    else
      if [[ $rc -ne 0 ]]; then
        echo "FAILED: grxcc refused $what at rv64, where it is legal:"
        tail -3 "$stem.log" | sed 's/^/        /'
        exit 1
      fi
      rm -f "$stem"
      echo "ok    $what still compiles at rv64 (the guard is width-gated)"
    fi
  }

  rv32_width_case "a long parameter" \
    'parameter .long n. of kernel .sum. is a long-width type' \
'#include <grx/grx.h>
__global__ void sum(long n, float* out) {
  if (threadIdx.x == 0) out[0] = (float)n;
}
int main() {
  float* out = nullptr;
  grxMalloc((void**)&out, 4);
  sum<<<1, 1>>>(7, out);
  grxDeviceSynchronize();
  grxFree(out);
  return 0;
}' long

  # The same width written through a name. A `long` is no narrower for being
  # called `i64`, and the diagnostic has to say what the name resolved to, or
  # the author is told to fix a parameter that already looks like `int`.
  rv32_width_case "a same-file alias of long" \
    'parameter .i64 n. of kernel .sum. is a long-width type .it resolves to .long' \
'#include <grx/grx.h>
typedef long i64;
__global__ void sum(i64 n, float* out) {
  if (threadIdx.x == 0) out[0] = (float)n;
}
int main() {
  float* out = nullptr;
  grxMalloc((void**)&out, 4);
  sum<<<1, 1>>>(7, out);
  grxDeviceSynchronize();
  grxFree(out);
  return 0;
}' alias

  # And the false refusal those rules produced once: `Foo::T` is a member
  # type, not the file-scope `T` that happens to share its name. A build-only
  # check would miss a wrong value, so this one RUNS and reads the result back.
  printf '%s\n' '#include <grx/grx.h>
#include <cstdio>
typedef long T;
struct Foo { typedef int T; };
__global__ void member_type(Foo::T n, float* out) {
  if (threadIdx.x == 0) out[0] = (float)n;
}
int main() {
  float* out = nullptr;
  if (grxMalloc((void**)&out, 4) != grxSuccess) return 77;
  grxMemset(out, 0, 4);
  member_type<<<1, 1>>>(6, out);
  grxDeviceSynchronize();
  float v = 0.0f;
  grxMemcpy(&v, out, 4, grxMemcpyDefault);
  grxFree(out);
  std::printf("member_type %.1f\n", v);
  return v == 6.0f ? 0 : 1;
}' > "$BUILD/grxcc_member_type.grx.cpp"
  rm -f "$BUILD/grxcc_member_type"
  "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
    "$BUILD/grxcc_member_type.grx.cpp" "${OBJS[@]}" $LIBS \
    -o "$BUILD/grxcc_member_type" >/dev/null
  rc=0
  "$BUILD/grxcc_member_type" || rc=$?
  case $rc in
    0) echo "ok    a qualified member type compiles and computes (Foo::T beside a file-scope T)" ;;
    77) echo "SKIPPED: no device for the qualified-member-type control." ;;
    *) echo "FAILED: the qualified-member-type control exited $rc."
       exit 1 ;;
  esac
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted host_matrix; then
echo
echo "==> HOST MATRIX GATE: grxcc targets a host that is not this one"
# GRX-G100 hangs off a GRX930, which is a RISC-V64 SoC -- so the host half of a
# GRXCP program has to compile for riscv64-linux-gnu, not only for the x86 box
# the simulator happens to run on. grxcc shells its host pass out to $CXX, so
# targeting another host is a matter of setting it; this gate is what says that
# is true rather than assumed.
#
# COMPILE, not link and not run. The driver in this container is built for
# x86_64, so there is nothing for a riscv64 object to link against here. What
# is proved is that the code grxcc GENERATES carries no x86 dependency.
# ci/build_mock.sh --host riscv64-linux-gnu proves the stronger thing about the
# runtime itself -- it cross-builds the whole mock stack and RUNS it under
# qemu-user, and a planted __builtin_ia32_rdtsc was watched failing there.
HOST_TRIPLE_ALT="${HOST_TRIPLE_ALT:-riscv64-linux-gnu}"
if [[ -z "$GRXGPU" || ! -d "$TOOLDIR/llvm-vortex" ]]; then
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
elif ! command -v "$HOST_TRIPLE_ALT-g++" >/dev/null 2>&1; then
  skip_gate "SKIPPED: no $HOST_TRIPLE_ALT-g++ (Debian/Ubuntu: g++-$HOST_TRIPLE_ALT)."
else
  CXX="$HOST_TRIPLE_ALT-g++" "$BUILD/grxcc" \
    --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
    --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" -c \
    "$ROOT/tests/grxcc/vecadd.grx.cpp" -o "$BUILD/vecadd_$HOST_TRIPLE_ALT.o" \
    > "$BUILD/hostmatrix.log" 2>&1 || {
      echo "FAIL  the host pass did not compile for $HOST_TRIPLE_ALT:"
      grep -E "error:" "$BUILD/hostmatrix.log" | head -3 | sed 's/^/        /'
      exit 1; }

  # And it has to BE that machine. A cross compiler that silently fell back to
  # the native target would pass a check that only looked at the exit code.
  machine="$("$HOST_TRIPLE_ALT-readelf" -h "$BUILD/vecadd_$HOST_TRIPLE_ALT.o" \
             2>/dev/null | sed -n 's/^ *Machine: *//p')"
  case "$machine" in
    *RISC-V*|*"$HOST_TRIPLE_ALT"*)
      echo "  ok    the host pass compiles for $HOST_TRIPLE_ALT ($machine)" ;;
    *)
      echo "FAIL  the object claims machine '$machine', not $HOST_TRIPLE_ALT"
      exit 1 ;;
  esac
fi
fi

if gate_wanted samples; then
echo
echo "==> CUDA SAMPLES GATE: eleven CUDA programs, compiled unmodified"
# The phase 4 exit gate's second claim. Every file in tests/cuda_samples is
# ordinary CUDA whose only concession to GRXCP is including grx_cuda_compat.h
# instead of cuda_runtime.h -- no grx* name appears in any of them, and none
# includes a grx/device/ header, because a CUDA file does not either.
#
# The first pass over these failed eleven times out of eleven. What that found
# is in tests/cuda_samples/README.md; the rule was that the platform changed and
# the samples did not.
#
# 11_histogram_atomics is the exception and is checked the other way round: on a
# build with no A extension it MUST refuse to compile, with a message naming the
# reason, because the alternative is an AMO the simulator aborts on silently.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  samples_failed=0
  for src in "$ROOT"/tests/cuda_samples/*.cu; do
    name="$(basename "$src" .cu)"
    if [[ "$name" == "11_histogram_atomics" ]]; then continue; fi
    if ! "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
         --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
         "$src" "${OBJS[@]}" $LIBS -o "$BUILD/sample_$name" \
         > "$BUILD/sample_$name.build.log" 2>&1; then
      echo "FAIL  $name did not compile:"
      grep -E "error:" "$BUILD/sample_$name.build.log" | head -3 | sed 's/^/        /'
      samples_failed=$((samples_failed + 1))
      continue
    fi
    if out="$("$BUILD/sample_$name" 2>&1)"; then
      echo "$out" | tail -1 | sed 's/^/  /'
    else
      rc=$?
      if [[ $rc -eq 77 ]]; then
        echo "  SKIPPED $name (no device)"
      else
        echo "FAIL  $name compiled but did not pass:"
        echo "$out" | tail -3 | sed 's/^/        /'
        samples_failed=$((samples_failed + 1))
      fi
    fi
  done

  # The atomics sample, checked for a refusal that names the reason. A build
  # WITH the extension is the other case and is expected to compile and run --
  # so this reads the device rather than assuming the configuration.
  atomics_log="$BUILD/sample_11_histogram_atomics.build.log"
  if "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
       --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
       "$ROOT/tests/cuda_samples/11_histogram_atomics.cu" "${OBJS[@]}" $LIBS \
       -o "$BUILD/sample_11" > "$atomics_log" 2>&1; then
    if "$BUILD/grx-smi" 2>/dev/null | grep -q 'capabilities.*atomics'; then
      "$BUILD/sample_11" | tail -1 | sed 's/^/  /'
    else
      echo "FAIL  atomicAdd compiled on a device that reports no atomics."
      echo "      An AMO here aborts the simulator with no message; see"
      echo "      docs/designs/cuda_mapping.md section 7.16."
      samples_failed=$((samples_failed + 1))
    fi
  elif grep -q "VX_CFG_EXT_A_ENABLE off" "$atomics_log"; then
    echo "  ok    atomicAdd refused by name on a build with no A extension"
  else
    echo "FAIL  the atomics sample failed for a reason that is not the atomics:"
    grep -E "error:" "$atomics_log" | head -3 | sed 's/^/        /'
    samples_failed=$((samples_failed + 1))
  fi

  if [[ $samples_failed -ne 0 ]]; then
    echo "FAILED: $samples_failed CUDA sample(s)"
    exit 1
  fi
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted showcase; then
echo
echo "==> SHOWCASE GATE: the workload recorded on simx and rtlsim, and a bundle that validates"
# Phase S1. Every item in tools/showcase/workload.json is recorded on each
# backend this sysroot can open, bundled with a manifest of digests, and
# validated. A bundle is published only after this gate passes; see
# tools/showcase/publish.sh. The control at the end plants a wrong cycle count
# and updates the manifest digest, so validation has to catch the record's own
# disagreement with its trace -- a validator nobody has watched fail is not a
# validator.
if [[ -n "$GRXGPU" && -d "$TOOLDIR/llvm-vortex" ]]; then
  SHOWCASE_ROOT="$BUILD/showcase"
  rm -rf "$SHOWCASE_ROOT"
  mkdir -p "$SHOWCASE_ROOT"
  SHOWCASE_ITEMS="$(python3 - "$ROOT/tools/showcase/workload.json" <<'PY'
import json, sys
print(" ".join(item["name"] for item in json.load(open(sys.argv[1]))["items"]))
PY
)"
  showcase_failed=0
  showcase_backends=0
  for backend in simx rtlsim; do
    if ! VORTEX_DRIVER="$backend" "$BUILD/grx-smi" --json >/dev/null 2>&1; then
      echo "  SKIPPED $backend: this sysroot has no $backend backend."
      continue
    fi
    showcase_backends=$((showcase_backends + 1))
    rec="$SHOWCASE_ROOT/$backend/records"
    mkdir -p "$rec"
    echo "  --- $backend"
    for item in $SHOWCASE_ITEMS; do
      log="$SHOWCASE_ROOT/$backend.$item.log"
      if ! "$ROOT/tools/showcase/record.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
           --backend "$backend" --out "$rec" --build "$BUILD/showcase-tools" "$item" \
           > "$log" 2>&1; then
        echo "  FAIL  $backend/$item did not record:"
        tail -5 "$log" | sed 's/^/        /'
        showcase_failed=1
        break
      fi
      echo "  ok    $backend/$item recorded"
    done
    if [[ $showcase_failed -ne 0 ]]; then break; fi
    bundle="$SHOWCASE_ROOT/$backend/bundle"
    if ! python3 "$ROOT/tools/showcase/bundle.py" build --records "$rec" \
         --out "$bundle" --backend "$backend"; then
      echo "  FAIL  $backend bundle did not build"
      showcase_failed=1
      break
    fi
    if ! python3 "$ROOT/tools/showcase/bundle.py" validate --bundle "$bundle"; then
      echo "  FAIL  $backend bundle did not validate"
      showcase_failed=1
      break
    fi
    if ! "$ROOT/tools/showcase/check.py" "$rec/01_vector_add.json" \
         --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" --build "$BUILD/showcase-tools"; then
      echo "  FAIL  $backend/01_vector_add did not reproduce its record"
      showcase_failed=1
      break
    fi
    control="$SHOWCASE_ROOT/$backend/control"
    rm -rf "$control"
    cp -r "$bundle" "$control"
    python3 - "$control" <<'PY'
import hashlib, json, pathlib, sys
bundle = pathlib.Path(sys.argv[1])
manifest = json.loads((bundle / "manifest.json").read_text())
entry = manifest["items"][0]
record_path = bundle / entry["record"]
record = json.loads(record_path.read_text())
if record["launches"]:
    record["launches"][0]["cycles"] = 1
else:
    record["result"]["stdout"] = "planted"
record_path.write_text(json.dumps(record, indent=2) + "\n")
entry["record_sha256"] = hashlib.sha256(record_path.read_bytes()).hexdigest()
(bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
PY
    if python3 "$ROOT/tools/showcase/bundle.py" validate --bundle "$control" \
         > "$SHOWCASE_ROOT/$backend.control.log" 2>&1; then
      echo "  FAIL  $backend control: a planted wrong number validated"
      showcase_failed=1
      break
    fi
    echo "  ok    $backend control: a planted wrong number fails validation"
  done
  if [[ $showcase_backends -eq 0 ]]; then
    skip_gate "SKIPPED: no showcase backend is available in this sysroot."
  elif [[ $showcase_failed -ne 0 ]]; then
    echo "FAILED: the showcase gate is red."
    exit 1
  fi
else
  skip_gate "SKIPPED: needs --grxgpu <path> and a device toolchain in $TOOLDIR."
fi
fi

if gate_wanted conformance; then
echo
echo "==> conformance report against the real device"
"$BUILD/grx-conform" | tail -14
fi

# The deferred verdicts belong to the gates that set them, not to the report
# section above, so they sit outside its guard: the report only runs in a full
# pass, and --only perf exists to read the PERF BASELINE verdict -- inside the
# guard, a red gate would leave the script exiting 0.
echo
scope="tier 2"
if [[ -n "$ONLY" ]]; then scope="gate $ONLY"; fi

if [[ "${PHASE3_FAILED:-0}" -ne 0 ]]; then
  echo "$scope FAILED on $DRIVER: the PHASE 3 EXIT GATE above is red."
  echo
  echo "It is red because the SIMT kernel it is measured against got faster,"
  echo "not because the tensor path regressed -- the bench prints both ratios."
  echo "The threshold stays at 5x until the tensor unit can fill the core;"
  echo "cuda_mapping.md 7.12 is what is in the way. Do not move it to match"
  echo "the measurement."
  echo
fi

if [[ "${PERF_FAILED:-0}" -ne 0 ]]; then
  echo "$scope FAILED on $DRIVER: the PERF BASELINE GATE above is red."
  echo "Everything after it was still run, deliberately, so that a cycle count"
  echo "moving cannot hide a wrong answer. Root-cause the delta, or regenerate"
  echo "with ci/check_perf.py --results $BUILD --regenerate and put the baseline"
  echo "diff in the same change as the code that moved it."
  echo
fi

if [[ "${PHASE3_FAILED:-0}" -ne 0 || "${PERF_FAILED:-0}" -ne 0 ]]; then
  echo "$scope FAILED on $DRIVER."
  exit 1
fi
if [[ -n "$ONLY" && "$GATE_SKIPPED" -ne 0 ]]; then
  echo "gate $ONLY SKIPPED on $DRIVER"
else
  echo "$scope passed on $DRIVER"
fi
