#!/usr/bin/env bash
# Compile a GRXCP device kernel into a .vxbin.
#
# This is what grxcc will do internally in phase 4. Having it as a script first
# means the device side is exercised and understood before a compiler driver
# tries to automate it, and it gives library kernels a way to build today.
#
#   ./ci/build_kernel.sh --grxgpu <path> --tooldir <path> \
#                        tests/kernels/vecadd/kernel.cpp -o vecadd.vxbin
#
# The device configuration comes from the INSTALLED sysroot ($VORTEX_PATH), not
# from grxgpu's VX_config.toml defaults -- see the comment at XCONFIGS below,
# and ci/README.md under "configuration provenance". --configs overrides it.
#
# The kernel compiles with VOLT (clang with +xvortex), links against the CTA
# runtime libvortex2.a, and is converted to a .vxbin by grxgpu's vxbin.py --
# which appends the VXSYMTAB footer that lets grxModuleGetFunction resolve an
# entry by name.
#
# PLACEMENT. The loader maps an image at the min_vma its .vxbin header carries
# and never relocates it, so an image has to be LINKED where it will live.
# --slot N picks 1 MiB slot N above the module base -- 0x180000000 + N * 1 MiB
# on RV64 -- which is how two modules come to be resident in one process
# (cuda_mapping.md 7.13). Slot 0 is the historical address, so an unqualified
# build is unchanged.
#
# PLACEMENT IS CHECKED AFTER PACKAGING, not trusted: min_vma must be the address
# that was asked for, the image must fit its slot, and it must end below the
# per-hart stack region. The driver does not fence that region off, so a slot
# that ran into it would be accepted and then overwritten by the next launch's
# stack -- silent corruption, not an error.
#
# -D NAME=VALUE passes a define to the kernel compile. It exists for the few
# tests whose point is that two builds of one source differ, which cannot be
# expressed with a runtime argument.
#
# --debug-prefix-map OLD=NEW rewrites a path prefix in the debug info, so a
# source line in a report does not name the machine that built it. Repeatable.

set -euo pipefail

GRXGPU=""
TOOLDIR="${TOOLDIR:-$HOME/tools}"
XLEN=""        # --xlen; empty takes the width of the kernel library it links
OUT=""
SRC=""
CONFIGS=""
CONFIGS_SET=0
SANITIZE=0
SLOT=0
SLOT_SIZE=$(( 1 << 20 ))
EXTRA_INCLUDES=()
EXTRA_DEFINES=()
DEBUG_PREFIX_MAP=()

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --grxgpu)  GRXGPU="$2"; shift 2 ;;
    --tooldir) TOOLDIR="$2"; shift 2 ;;
    --xlen)    XLEN="$2"; shift 2 ;;
    --configs) CONFIGS="$2"; CONFIGS_SET=1; shift 2 ;;
    --sanitize) SANITIZE=1; shift ;;
    --slot)    SLOT="$2"; shift 2 ;;
    -I)        EXTRA_INCLUDES+=("-I$2"); shift 2 ;;
    -D)        EXTRA_DEFINES+=("-D$2"); shift 2 ;;
    --debug-prefix-map) DEBUG_PREFIX_MAP+=("$2"); shift 2 ;;
    -o)        OUT="$2"; shift 2 ;;
    -h|--help) sed -n '2,33p' "$0" | sed 's|^# \{0,1\}||'; exit 0 ;;
    *)         SRC="$1"; shift ;;
  esac
done

[[ -n "$SRC" && -f "$SRC" ]] || { echo "error: no kernel source given" >&2; exit 2; }
[[ "$SLOT" =~ ^[0-9]+$ ]] || {
  echo "error: --slot takes a non-negative integer, got '$SLOT'" >&2; exit 2; }
[[ -n "$GRXGPU" && -f "$GRXGPU/VX_config.toml" ]] || {
  echo "error: --grxgpu must point at a grxgpu checkout" >&2; exit 2; }
OUT="${OUT:-${SRC%.*}.vxbin}"

GRXGPU="$(cd "$GRXGPU" && pwd)"
BUILD="$GRXGPU/build"

# The built kernel library is the ground truth for the width: a sysroot
# configured with --xlen 32 holds ELF32 objects, and linking them at 64 fails
# with "target emulation elf32-littleriscv does not match elf64-littleriscv".
# --xlen still overrides this.
if [[ -z "$XLEN" ]]; then
  XLEN=64
  lib="$BUILD/sw/kernel/libvortex2.a"
  if [[ -f "$lib" ]] && ! readelf -h "$lib" 2>/dev/null | grep ELF64 >/dev/null; then
    XLEN=32
  fi
fi
LLVM="$TOOLDIR/llvm-vortex"
RVT="$TOOLDIR/riscv${XLEN}-gnu-toolchain"
LIBC="$TOOLDIR/libc${XLEN}"
LIBCRT="$TOOLDIR/libcrt${XLEN}"

for d in "$LLVM" "$RVT" "$LIBC" "$LIBCRT"; do
  [[ -d "$d" ]] || { echo "error: missing $d (run ci/install_toolchain.sh)" >&2; exit 1; }
done
[[ -f "$BUILD/sw/kernel/libvortex2.a" ]] || {
  echo "error: $BUILD/sw/kernel/libvortex2.a not found." >&2
  echo "       Configure grxgpu with --tooldir=$TOOLDIR and run: make -C build/sw/kernel" >&2
  exit 1; }

# The device build must see exactly the configuration the runtime was built
# with; gen_config.py is the same generator grxgpu uses for its own kernels.
#
# "Exactly" is the whole point, and it does not happen by itself. VX_config.toml
# is the small baseline with the tensor unit off; a sysroot built with
# CONFIGS="-DVX_CFG_EXT_TCU_ENABLE ..." is a different machine, and compiling a
# kernel from the toml alone produces device code for hardware that is not the
# hardware the runtime will run it on. ci/build_sysroot.sh records the string it
# used; read it back here.
if [[ "$CONFIGS_SET" == "0" && -n "${VORTEX_PATH:-}" ]]; then
  if [[ -f "$VORTEX_PATH/share/grxcp/device_configs" ]]; then
    CONFIGS="$(cat "$VORTEX_PATH/share/grxcp/device_configs")"
  else
    echo "warning: $VORTEX_PATH has no recorded configuration." >&2
    echo "         Building from VX_config.toml defaults, which may not be the" >&2
    echo "         configuration the runtime was built with. Rebuild the sysroot" >&2
    echo "         with ci/build_sysroot.sh, or pass --configs explicitly." >&2
  fi
fi

XCONFIGS="$(cd "$GRXGPU" && python3 ci/gen_config.py \
  --config="$GRXGPU/VX_config.toml" --cflags="-DVX_CFG_XLEN=$XLEN $CONFIGS")"

# Print the parts a kernel author actually depends on. A silent build is how a
# tensor-core test ends up passing without a tensor core.
echo "==> device configuration"
for feature in EXT_TCU_ENABLED EXT_DXA_ENABLED TCU_FP16_ENABLED TCU_WGMMA_ENABLED \
               NUM_THREADS NUM_WARPS; do
  value="$(printf '%s\n' $XCONFIGS | sed -n "s/^-DVX_CFG_${feature}=//p" | tail -1)"
  printf '    %-20s %s\n' "$feature" "${value:-<unset>}"
done

if [[ "$XLEN" == "64" ]]; then
  ARCH=(-march=rv64imafd -mabi=lp64d); MODULE_BASE=0x180000000; STACK_BASE=0x1FFFF0000
else
  ARCH=(-march=rv32imaf  -mabi=ilp32f); MODULE_BASE=0x80000000;  STACK_BASE=0xFFFF0000
fi
STARTUP_ADDR=$(( MODULE_BASE + SLOT * SLOT_SIZE ))

DEBUG_FLAGS=()
for map in "${DEBUG_PREFIX_MAP[@]+"${DEBUG_PREFIX_MAP[@]}"}"; do
  DEBUG_FLAGS+=("-fdebug-prefix-map=$map")
done

# Flags every device translation unit here shares, so the sanitizer runtime is
# built for exactly the machine the kernel is built for.
COMMON=(
  --target="riscv${XLEN}-unknown-elf"
  --sysroot="$RVT/riscv${XLEN}-unknown-elf"
  --gcc-toolchain="$RVT"
  -Xclang -target-feature -Xclang +xvortex
  -Xclang -target-feature -Xclang +zicond
  -mllvm -disable-loop-idiom-all -Wno-unused-command-line-argument
  "${ARCH[@]}" -O3 -mcmodel=medany -fno-rtti -fno-exceptions
  -nostartfiles -nostdlib -fdata-sections -ffunction-sections
  -I"$ROOT/include" -I"$(dirname "$SRC")"
  -I"$GRXGPU/sw/kernel/include" -I"$BUILD/sw" -I"$BUILD/hw" -I"$GRXGPU/sw/common"
  "${EXTRA_INCLUDES[@]+"${EXTRA_INCLUDES[@]}"}"
  -DNDEBUG -D__VORTEX__ -DKMU_ENABLE $XCONFIGS
  "${EXTRA_DEFINES[@]+"${EXTRA_DEFINES[@]}"}"
  "${DEBUG_FLAGS[@]+"${DEBUG_FLAGS[@]}"}"
)

# --sanitize: instrument the kernel for grx-sanitize.
#
# The threshold of 0 forces AddressSanitizer to OUTLINE every check as a call
# to __asan_loadN / __asan_storeN instead of inlining a shadow-memory probe.
# src/device/grx_sanitize_rt.cpp implements those calls against the allocation
# table the host uploads, so no shadow map is needed -- see the header there.
# Stack and global instrumentation are off because nothing implements the
# redzones they depend on; claiming them would report an all-clear the runtime
# has not earned.
#
# -g is not optional under --sanitize: a finding without a source line is a
# hex address and a shrug.
SAN_FLAGS=()
EXTRA_OBJS=()
if [[ "$SANITIZE" == "1" ]]; then
  SAN_RT="$ROOT/src/device/grx_sanitize_rt.cpp"
  [[ -f "$SAN_RT" ]] || { echo "error: $SAN_RT not found" >&2; exit 1; }
  #
  # Three flag choices here are load-bearing.
  #
  # kernel-address, not address. Both emit the same __asan_loadN/__asan_storeN
  # callbacks; -fsanitize=address additionally emits a module constructor that
  # calls __asan_init and registers globals, aimed at a hosted runtime that
  # does not exist here. KASan is the freestanding spelling: no constructor,
  # no init, nothing to run before main on a device that has no main.
  #
  # -Xclang, because the driver refuses either spelling for a bare-metal
  # riscv64 target: it cannot find libclang_rt.asan-riscv64.a, which does not
  # exist and never will. The refusal is about the RUNTIME, not the
  # instrumentation, and the runtime is the part we supply
  # (src/device/grx_sanitize_rt.cpp). Passing the flag to cc1 asks for exactly
  # the instrumentation and nothing else.
  #
  # -gline-tables-only -gdwarf-4, not -g. A finding without a source line is a
  # hex address and a shrug, so some debug info is mandatory -- but linking an
  # instrumented kernel object built with full DWARF-5 -g against the device
  # link script segfaults ld.lld 20.1.8 from llvm-vortex. Line tables in
  # DWARF-4 link cleanly and carry everything llvm-symbolizer needs. Neither
  # form reaches the device: vxbin.py packages allocatable sections only.
  SAN_FLAGS=(
    -Xclang -fsanitize=kernel-address
    -mllvm -asan-instrumentation-with-call-threshold=0
    -mllvm -asan-stack=0
    -mllvm -asan-globals=0
    -gline-tables-only -gdwarf-4
  )
  echo "==> compiling the sanitizer runtime (uninstrumented)"
  # Uninstrumented on purpose: an instrumented check calls itself. Same debug
  # flavour as the kernel -- mixing DWARF-5 here with an instrumented object
  # reproduces the same ld.lld crash.
  "$LLVM/bin/clang++" "${COMMON[@]}" -gline-tables-only -gdwarf-4 \
    -c "$SAN_RT" -o "${OUT%.vxbin}.san.o"
  EXTRA_OBJS+=("${OUT%.vxbin}.san.o")
fi

[[ "$SANITIZE" == "1" ]] && LABEL=" (sanitized)" || LABEL=""
echo "==> compiling $(basename "$SRC") with VOLT$LABEL"
"$LLVM/bin/clang++" "${COMMON[@]}" \
  "${SAN_FLAGS[@]+"${SAN_FLAGS[@]}"}" \
  "$SRC" \
  "${EXTRA_OBJS[@]+"${EXTRA_OBJS[@]}"}" \
  -Wl,-Bstatic,--gc-sections,-T,"$GRXGPU/sw/kernel/scripts/link${XLEN}.ld",--defsym=STARTUP_ADDR=$STARTUP_ADDR \
  "$BUILD/sw/kernel/libvortex2.a" \
  -L"$LIBC/lib" -lm -lc \
  "$LIBCRT/lib/baremetal/libclang_rt.builtins-riscv${XLEN}.a" \
  -o "${OUT%.vxbin}.elf"

echo "==> packaging .vxbin"
OBJCOPY="$LLVM/bin/llvm-objcopy" \
  python3 "$GRXGPU/sw/kernel/scripts/vxbin.py" "${OUT%.vxbin}.elf" "$OUT"

echo "==> placement"
# Read the packed header back -- [min_vma:u64][max_vma:u64] -- instead of
# trusting the flag that was passed. Trusting it would miss the case this check
# exists for: a --defsym that did not take effect, or an image that grew past
# its slot without anyone noticing.
vxbin_u64() {
  od -An -tu8 -N16 "$OUT" | tr -s ' \r\n' ' ' | sed 's/^ *//; s/ *$//' \
    | cut -d' ' -f"$1"
}
MIN_VMA="$(vxbin_u64 1)"
MAX_VMA="$(vxbin_u64 2)"
if [[ -z "$MIN_VMA" || -z "$MAX_VMA" ]] || (( MAX_VMA <= MIN_VMA )); then
  echo "error: $OUT has no usable address header (min='$MIN_VMA' max='$MAX_VMA')" >&2
  exit 1
fi
IMAGE_BYTES=$(( MAX_VMA - MIN_VMA ))

# The stack floor. The kernel takes sp from VX_MEM_STACK_BASE_ADDR and walks one
# 8 KiB image per hart down from it, so everything below that base minus the
# hart images belongs to running launches. Read the configured VX_types.h when
# the build has one, so this follows the configuration the kernel was compiled
# against rather than a copy of the memory map kept here.
STACK_LOG2=13
STACK_FROM_HDR=""
if [[ -f "$BUILD/sw/VX_types.h" ]]; then
  STACK_FROM_HDR="$(sed -n 's/^#define VX_MEM_STACK_BASE_ADDR[[:space:]]\{1,\}\([0-9]\{1,\}\).*/\1/p' \
    "$BUILD/sw/VX_types.h" | tail -1)"
  STACK_LOG2="$(sed -n 's/^#define VX_MEM_STACK_LOG2_SIZE[[:space:]]\{1,\}\([0-9]\{1,\}\).*/\1/p' \
    "$BUILD/sw/VX_types.h" | tail -1)"
  STACK_LOG2="${STACK_LOG2:-13}"
fi
STACK_BASE="${STACK_FROM_HDR:-$STACK_BASE}"

# The hart count is what turns the stack base into a floor. A configuration
# without it cannot answer, and says so rather than guessing.
cfgval() { printf '%s\n' $XCONFIGS | sed -n "s/^-DVX_CFG_$1=//p" | tail -1; }
CL="$(cfgval NUM_CLUSTERS)"; CORES="$(cfgval NUM_CORES)"
WARPS="$(cfgval NUM_WARPS)"; THREADS="$(cfgval NUM_THREADS)"
STACK_FLOOR=""; HARTS=""
if [[ "$CL" =~ ^[0-9]+$ && "$CORES" =~ ^[0-9]+$ && \
      "$WARPS" =~ ^[0-9]+$ && "$THREADS" =~ ^[0-9]+$ ]]; then
  HARTS=$(( CL * CORES * WARPS * THREADS ))
  STACK_FLOOR=$(( STACK_BASE - (HARTS << STACK_LOG2) ))
fi

printf '    slot                 %s of %s bytes\n' "$SLOT" "$SLOT_SIZE"
printf '    link base            %s\n' "$(printf '0x%x' "$STARTUP_ADDR")"
printf '    image                %s..%s (%s bytes of a %s-byte slot)\n' \
  "$(printf '0x%x' "$MIN_VMA")" "$(printf '0x%x' "$MAX_VMA")" "$IMAGE_BYTES" \
  "$SLOT_SIZE"
if [[ -n "$STACK_FLOOR" ]]; then
  printf '    stack floor          %s (%s harts x %s bytes below %s)\n' \
    "$(printf '0x%x' "$STACK_FLOOR")" "$HARTS" "$(( 1 << STACK_LOG2 ))" \
    "$(printf '0x%x' "$STACK_BASE")"
  printf '    slots below floor    %s\n' \
    "$(( (STACK_FLOOR - MODULE_BASE) / SLOT_SIZE ))"
else
  printf '    stack floor          not derived: no NUM_* in the device configuration.\n'
  printf '                         Checked against the stack base %s only.\n' \
    "$(printf '0x%x' "$STACK_BASE")"
fi

PLACEMENT_OK=1
if (( MIN_VMA != STARTUP_ADDR )); then
  echo "error: the image links at $(printf '0x%x' "$MIN_VMA"), not at the requested" \
       "$(printf '0x%x' "$STARTUP_ADDR")." >&2
  echo "       The loader maps an image where its header says and does not relocate," >&2
  echo "       so this file would land where it was not linked." >&2
  PLACEMENT_OK=0
fi
if (( IMAGE_BYTES > SLOT_SIZE )); then
  echo "error: the image is $IMAGE_BYTES bytes and a slot is $SLOT_SIZE." >&2
  echo "       Two images that overrun their slots overlap at load time; refusing" >&2
  echo "       here is what moves that failure into the build. Split the kernels or" >&2
  echo "       raise SLOT_SIZE, and keep the slots clear of the stack floor." >&2
  PLACEMENT_OK=0
fi
if [[ -z "$STACK_FLOOR" ]] && (( MAX_VMA > STACK_BASE )); then
  echo "error: the image ends at $(printf '0x%x' "$MAX_VMA"), past the stack base" \
       "$(printf '0x%x' "$STACK_BASE")." >&2
  echo "       The hart count could not be derived, so the stack floor is unknown and" >&2
  echo "       this is the only bound available. Fix the device configuration or use" >&2
  echo "       a lower slot." >&2
  PLACEMENT_OK=0
fi
if [[ -n "$STACK_FLOOR" ]] && (( MAX_VMA > STACK_FLOOR )); then
  echo "error: the image ends at $(printf '0x%x' "$MAX_VMA"), past the stack floor" \
       "$(printf '0x%x' "$STACK_FLOOR")." >&2
  echo "       The per-hart stacks descend from $(printf '0x%x' "$STACK_BASE"), and" >&2
  echo "       nothing in the driver fences them off: the image would be accepted" >&2
  echo "       and then overwritten by the next launch's stack. Use a lower slot." >&2
  PLACEMENT_OK=0
fi
[[ "$PLACEMENT_OK" == "1" ]] || exit 1

echo "==> entry points"
"$LLVM/bin/llvm-nm" "${OUT%.vxbin}.elf" | grep '__vx_kentry_' | sed 's/^/    /'
echo "$OUT"
