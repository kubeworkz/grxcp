#!/usr/bin/env bash
# GRXCP_REQUIRE_HOST_MATRIX must fail when the cross compiler is missing, and
# must not be cancelled by the opt-out. Every case stops before a compile, so
# this needs no cross toolchain and costs about a second.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_MOCK="$ROOT/ci/build_mock.sh"
INCLUDE="$(mktemp -d)"
trap 'rm -rf "$INCLUDE"' EXIT
: > "$INCLUDE/vortex2.h"

# A triple no machine has. The compiler lookup fails exactly as it does when
# the riscv64 package is absent, whatever this host has installed.
MISSING=no-such-linux-gnu

failures=0

# The control: without strict mode a missing compiler is still a skip, or the
# cases below would pass against a script that fails everything.
out="$(env -u GRXCP_REQUIRE_HOST_MATRIX -u GRXCP_NO_HOST_MATRIX \
  bash "$BUILD_MOCK" --vortex-include "$INCLUDE" --host "$MISSING" 2>&1)"
rc=$?
if [[ $rc -ne 0 ]]; then
  echo "  FAIL  no strict mode: a missing compiler failed the build (exit $rc)"
  failures=1
elif [[ "$out" != *"SKIPPED: no $MISSING-g++"* ]]; then
  echo "  FAIL  no strict mode: the missing compiler was not reported as a skip"
  failures=1
fi

out="$(env -u GRXCP_NO_HOST_MATRIX GRXCP_REQUIRE_HOST_MATRIX=1 \
  bash "$BUILD_MOCK" --vortex-include "$INCLUDE" --host "$MISSING" 2>&1)"
rc=$?
if [[ $rc -eq 0 ]]; then
  echo "  FAIL  strict mode: a missing compiler still passed"
  failures=1
elif [[ "$out" != *"FAILED: the host matrix is required and cannot run."* ]]; then
  echo "  FAIL  strict mode: the failure did not say why"
  failures=1
fi

# The opt-out must not be able to win. This case stops at argument checking,
# so it needs no include directory.
out="$(env GRXCP_REQUIRE_HOST_MATRIX=1 GRXCP_NO_HOST_MATRIX=1 \
  bash "$BUILD_MOCK" 2>&1)"
rc=$?
if [[ $rc -eq 0 ]]; then
  echo "  FAIL  strict mode: GRXCP_NO_HOST_MATRIX turned the matrix off"
  failures=1
elif [[ "$out" != *"GRXCP_NO_HOST_MATRIX=1 skips the matrix"* ]]; then
  echo "  FAIL  strict mode: the opt-out conflict did not say why"
  failures=1
fi

if [[ $failures -eq 0 ]]; then
  echo "  ok    strict mode fails on a missing compiler and on the opt-out"
fi
exit "$failures"
