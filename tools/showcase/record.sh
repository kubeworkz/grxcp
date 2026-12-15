#!/usr/bin/env bash
# record.sh -- run one showcase item and write its record.
#
#   tools/showcase/record.sh --grxgpu <path> --tooldir <path> --out <dir> <item>
#
# <item> is a name in tools/showcase/workload.json, or a path to one of its
# sources. Writes <dir>/<item>.json and <dir>/<item>.trace.json.
#
# What runs depends on the item's kind:
#   sample     a CUDA file from tests/cuda_samples, compiled by grxcc
#   library    tests/bench/gemm_cycles.cpp, linked against grxBLAS
#   sanitizer  tests/kernels/sanitize/main.cpp under grx-sanitize, with an
#              instrumented kernel built by ci/build_kernel.sh --sanitize
#
# Every kind runs twice: plainly, for the result stream and exit code; and
# under grx-prof, for the trace and the per-launch cycles. The runtime, tools
# and libraries are built into a private directory; the tools are rebuilt
# whenever their sources change.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"

SAMPLE=""
OUT=""
BACKEND="simx"
GRXGPU="${GRXGPU:-}"
TOOLDIR="${TOOLDIR:-$HOME/tools}"
BUILD="${SHOWCASE_BUILD:-$ROOT/build-showcase}"

usage() {
  echo "usage: record.sh --grxgpu <path> --tooldir <path> --out <dir>" \
       "[--backend simx|rtlsim] [--build <dir>] <item>" >&2
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --grxgpu)  GRXGPU="$2"; shift 2 ;;
    --tooldir) TOOLDIR="$2"; shift 2 ;;
    --out)     OUT="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --build)   BUILD="$2"; shift 2 ;;
    -h|--help) usage ;;
    -*) echo "record.sh: unknown option $1" >&2; usage ;;
    *)  SAMPLE="$1"; shift ;;
  esac
done
[[ -n "$SAMPLE" && -n "$OUT" ]] || usage

if [[ -z "${VORTEX_PATH:-}" || ! -f "$VORTEX_PATH/lib/pkgconfig/vortex-runtime.pc" ]]; then
  echo "record.sh: VORTEX_PATH must point at an installed GRX-G100 sysroot." >&2
  exit 1
fi
if [[ -z "$GRXGPU" ]]; then
  echo "record.sh: --grxgpu <path> is required." >&2
  exit 2
fi
if [[ ! -d "$TOOLDIR/llvm-vortex" ]]; then
  echo "record.sh: no device toolchain in $TOOLDIR." >&2
  exit 1
fi

META="$(python3 - "$ROOT" "$SAMPLE" <<'PY'
import json, os, sys
root, sample = sys.argv[1], sys.argv[2]
with open(os.path.join(root, "tools/showcase/workload.json"), encoding="utf-8") as f:
    wl = json.load(f)
item = None
if "/" in sample or sample.endswith((".cu", ".cpp")):
    rel = os.path.relpath(os.path.abspath(sample), root).replace(os.sep, "/")
    item = next((i for i in wl["items"] if i["source"] == rel), None)
    if item is None:
        sys.exit(f"not in tools/showcase/workload.json: {rel}")
else:
    item = next((i for i in wl["items"] if i["name"] == sample), None)
    if item is None:
        sys.exit(f"no item named {sample} in tools/showcase/workload.json")
fields = [item["name"], item["kind"], item["source"],
          item.get("driver", ""), item.get("scenario", "")]
print("|".join(fields))
PY
)" || { echo "record.sh: unknown item '$SAMPLE'" >&2; exit 2; }
IFS='|' read -r NAME KIND SRC DRIVER SCENARIO <<< "$META"
SRC_ABS="$ROOT/$SRC"
[[ -f "$SRC_ABS" ]] || { echo "record.sh: missing source $SRC" >&2; exit 1; }

export PKG_CONFIG_PATH="$VORTEX_PATH/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
export LD_LIBRARY_PATH="$VORTEX_PATH/runtime/lib:${LD_LIBRARY_PATH:-}"
export VORTEX_DRIVER="$BACKEND"
export TOOLDIR   # how grx-sanitize finds llvm-symbolizer

CXX="${CXX:-g++}"
CXXFLAGS="-std=c++17 -Wall -Wextra -O1 -g -I$ROOT/include $(pkg-config --cflags vortex-runtime)"
LIBS="$(pkg-config --libs vortex-runtime)"

mkdir -p "$BUILD" "$OUT"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

STAMP="$(cd "$ROOT" && find src/runtime include/grx tools/grxcc tools/grx-prof \
  tools/grx-smi tools/grx-sanitize tools/common ci/build_kernel.sh -type f -print0 \
  | sort -z | xargs -0 sha256sum | sha256sum | cut -c1-64)"

OBJS=()
for src in "$ROOT"/src/runtime/*.cpp; do
  OBJS+=("$BUILD/$(basename "${src%.cpp}").o")
done

if [[ ! -f "$BUILD/.source-digest" || "$(cat "$BUILD/.source-digest")" != "$STAMP" \
      || ! -x "$BUILD/grxcc" || ! -x "$BUILD/grx-prof" || ! -x "$BUILD/grx-smi" \
      || ! -x "$BUILD/grx-sanitize" ]]; then
  echo "==> building the runtime and tools in $BUILD" >&2
  : > "$BUILD/compile.log"
  i=0
  for src in "$ROOT"/src/runtime/*.cpp; do
    if ! $CXX $CXXFLAGS -c "$src" -o "${OBJS[$i]}" >> "$BUILD/compile.log" 2>&1; then
      echo "record.sh: compile failed for $src:" >&2
      tail -20 "$BUILD/compile.log" >&2
      exit 1
    fi
    i=$((i + 1))
  done
  for tool in grx-smi grx-prof grxcc grx-sanitize; do
    if ! $CXX $CXXFLAGS -c "$ROOT/tools/$tool/main.cpp" -o "$BUILD/$tool.o" \
         >> "$BUILD/compile.log" 2>&1; then
      echo "record.sh: compile failed for $tool:" >&2
      tail -20 "$BUILD/compile.log" >&2
      exit 1
    fi
    if [[ "$tool" == "grx-smi" ]]; then
      $CXX "${OBJS[@]}" "$BUILD/$tool.o" $LIBS -o "$BUILD/$tool"
    else
      $CXX "$BUILD/$tool.o" -o "$BUILD/$tool"
    fi
  done
  printf '%s\n' "$STAMP" > "$BUILD/.source-digest"
fi

show_log() {
  echo "record.sh: $1 failed:" >&2
  tail -20 "$TMP/build.log" >&2
  exit 1
}

BIN="$BUILD/showcase_$NAME"
echo "==> compiling $SRC ($KIND)" >&2
case "$KIND" in
  sample)
    # Compiled from the repository root with the source's relative path, so
    # the device ELF records a path that does not depend on the checkout.
    ( cd "$ROOT" && "$BUILD/grxcc" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
        --build-kernel "$ROOT/ci/build_kernel.sh" -I "$ROOT/include" \
        "$SRC" "${OBJS[@]}" $LIBS -o "$BIN" ) > "$TMP/build.log" 2>&1 \
      || show_log "compiling $SRC"
    ;;
  library)
    $CXX $CXXFLAGS -c "$ROOT/src/libs/grxblas/grxblas.cpp" -o "$BUILD/grxblas.o" \
      > "$TMP/build.log" 2>&1 || show_log "compiling grxblas.cpp"
    "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" --tooldir "$TOOLDIR" \
      "$ROOT/src/libs/kernels_all.cpp" -o "$BUILD/grxlibs_kernels.vxbin" \
      >> "$TMP/build.log" 2>&1 || show_log "building grxlibs_kernels.vxbin"
    $CXX $CXXFLAGS -c "$SRC_ABS" -o "$TMP/item.o" \
      >> "$TMP/build.log" 2>&1 || show_log "compiling $SRC"
    $CXX "${OBJS[@]}" "$BUILD/grxblas.o" "$TMP/item.o" $LIBS -o "$BIN" \
      >> "$TMP/build.log" 2>&1 || show_log "linking $NAME"
    ;;
  sanitizer)
    # Both sources are compiled from the repository root with relative paths:
    # the sanitizer's report names the source line, and that path must not
    # depend on where the checkout lives.
    ( cd "$ROOT" && "$ROOT/ci/build_kernel.sh" --grxgpu "$GRXGPU" \
        --tooldir "$TOOLDIR" --sanitize --debug-prefix-map "$ROOT=" "$SRC" \
        -o "$BUILD/showcase_$NAME.vxbin" ) > "$TMP/build.log" 2>&1 \
      || show_log "building the instrumented kernel"
    ( cd "$ROOT" && $CXX $CXXFLAGS -I"$(dirname "$DRIVER")" -c "$DRIVER" \
        -o "$TMP/item.o" ) >> "$TMP/build.log" 2>&1 \
      || show_log "compiling $DRIVER"
    $CXX "${OBJS[@]}" "$TMP/item.o" $LIBS -o "$BIN" \
      >> "$TMP/build.log" 2>&1 || show_log "linking $NAME"
    ;;
  *)
    echo "record.sh: unknown kind '$KIND'" >&2
    exit 1
    ;;
esac

echo "==> running $NAME on $BACKEND" >&2
RC=0
case "$KIND" in
  sanitizer)
    "$BUILD/grx-sanitize" -- "$BIN" "$BUILD/showcase_$NAME.vxbin" "$SCENARIO" \
      > "$TMP/stdout" 2> "$TMP/stderr" || RC=$?
    ;;
  *)
    "$BIN" > "$TMP/stdout" 2> "$TMP/stderr" || RC=$?
    ;;
esac

TRACE="$OUT/$NAME.trace.json"
PROF_RC=0
case "$KIND" in
  sanitizer)
    "$BUILD/grx-prof" --quiet --out "$TRACE" -- "$BUILD/grx-sanitize" -- \
      "$BIN" "$BUILD/showcase_$NAME.vxbin" "$SCENARIO" \
      > "$TMP/prof.out" 2> "$TMP/prof.err" || PROF_RC=$?
    ;;
  *)
    "$BUILD/grx-prof" --quiet --out "$TRACE" -- "$BIN" \
      > "$TMP/prof.out" 2> "$TMP/prof.err" || PROF_RC=$?
    ;;
esac
if [[ ! -s "$TRACE" ]]; then
  echo "record.sh: grx-prof wrote no trace (rc $PROF_RC):" >&2
  cat "$TMP/prof.err" >&2
  exit 1
fi

"$BUILD/grx-smi" --json > "$TMP/smi.json"

BUILD_SHA="$(git -C "$ROOT" rev-parse HEAD)"
DIRTY=false
if [[ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no)" ]]; then
  DIRTY=true
fi
GRXCC_SHA="$(sha256sum "$BUILD/grxcc" | cut -d' ' -f1)"
SYSROOT_VERSION="$(pkg-config --modversion vortex-runtime)"
SYSROOT_CONFIGS=""
if [[ -f "$VORTEX_PATH/share/grxcp/device_configs" ]]; then
  SYSROOT_CONFIGS="$(cat "$VORTEX_PATH/share/grxcp/device_configs")"
fi
CLANG_VERSION="$("$TOOLDIR/llvm-vortex/bin/clang" --version 2>/dev/null | head -1 || true)"
RECORDED_AT="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

python3 - "$OUT/$NAME.json" "$NAME" "$KIND" "$SRC" "$SRC_ABS" "$BACKEND" "$RC" \
  "$BUILD_SHA" "$DIRTY" "$GRXCC_SHA" "$SYSROOT_VERSION" "$SYSROOT_CONFIGS" \
  "$CLANG_VERSION" "$TMP/smi.json" "$TMP/stdout" "$TMP/stderr" "$TRACE" \
  "$NAME.trace.json" "$RECORDED_AT" <<'PY'
import hashlib, json, re, sys

(out_path, name, kind, src_rel, src_abs, backend, rc, build_sha, dirty,
 grxcc_sha, sysroot_version, sysroot_configs, clang_version, smi_path,
 stdout_path, stderr_path, trace_path, trace_rel, recorded_at) = sys.argv[1:20]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()

def read_text(path):
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()

stdout = read_text(stdout_path)
stderr = read_text(stderr_path)
exit_code = int(rc)

# The verdict stream and pass rule depend on the kind; see README.md.
if kind == "sanitizer":
    verdict = stderr
    lines = [line.strip() for line in verdict.splitlines() if line.strip()]
    mark = lines[-1] if lines else ""
    passed = (exit_code != 0
              and re.match(r"^grx-sanitize: \d+ findings?$", mark) is not None
              and "=== grx-sanitize:" in stderr)
else:
    verdict = stdout
    lines = [line.strip() for line in verdict.splitlines() if line.strip()]
    mark = lines[-1] if lines else ""
    passed = exit_code == 0 and mark.startswith("PASSED")

with open(smi_path, encoding="utf-8") as f:
    devices = json.load(f)
if not isinstance(devices, list) or not devices:
    sys.exit("record.sh: grx-smi returned no device")

with open(trace_path, encoding="utf-8") as f:
    trace = json.load(f)
launches = []
for event in trace.get("traceEvents", []):
    if event.get("ph") == "X" and event.get("cat") == "launch":
        args = event.get("args", {})
        cycles = args.get("device.cycles")
        launches.append({
            "name": event.get("name", ""),
            "cycles": None if cycles is None else int(cycles),
        })

record = {
    "schema": 1,
    "sample": name,
    "source": {"path": src_rel, "sha256": sha256_file(src_abs)},
    "backend": backend,
    "build": {"sha": build_sha, "dirty": dirty == "true"},
    "grxcc": {"sha256": grxcc_sha},
    "sysroot": {
        "version": sysroot_version,
        "device_configs": sysroot_configs or None,
        "toolchain": clang_version or None,
    },
    "device": devices[0],
    "recorded_at": recorded_at,
    "result": {
        "exit_code": exit_code,
        "pass": passed,
        "mark": mark,
        "stdout": stdout,
        "stderr": stderr,
    },
    "launches": launches,
    "trace": {"path": trace_rel, "sha256": sha256_file(trace_path)},
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(record, f, indent=2)
    f.write("\n")
print(f"record.sh: wrote {out_path}" + ("" if passed else " (run did not pass)"))
PY
