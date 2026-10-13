#!/usr/bin/env bash
# Build the native CorrBound pipeline into ONE shared object: libcorrnative.so
#   cparse.c   native SQL parser            statidx.c  stat blob resolver
#   native.c   stats/ids orchestration      native_tensor.c  single-call entry (nt_*)
#   tensor_ip.c + ckernel.c  2-way SVD dots + k>=3 generalized inner products
# Flags: the stat/parse parts are built
# WITHOUT -frounding-math (bit parity with the Python/DuckDB float64 path); the kernels
# are built with -frounding-math (they run under FE_UPWARD -> sound upper bound),
# -fopenmp, -mno-avx512f (avoid AVX-512 downclocking) and -fno-tree-vectorize.
# Needs x86-64 with AVX2 (the kernels use 256-bit intrinsics); exits with code 3 otherwise.
# Usage: bash src/corrbound/native/build.sh [-h|--help]
# Env:   CORRBOUND_CC (default /usr/bin/gcc; the generic $CC is ignored on purpose: conda
#        environments point it to their own gcc), CORRBOUND_MARCH (default -march=native)
# Output: src/corrbound/native/libcorrnative.so (~5 s)
set -euo pipefail
case "${1:-}" in
  -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
  "") ;;
  *) echo "build.sh: unknown argument '$1' (see --help)" >&2; exit 2 ;;
esac
HERE="$(cd "$(dirname "$0")" && pwd)"
CC="${CORRBOUND_CC:-/usr/bin/gcc}"
command -v "$CC" >/dev/null 2>&1 || CC=gcc
ARCH="${CORRBOUND_MARCH:--march=native}"
if ! echo | "$CC" $ARCH -dM -E - 2>/dev/null | grep -q '__AVX2__'; then
  echo "build.sh: $CC $ARCH does not target AVX2 ($(uname -m)); the native pipeline needs x86-64 with AVX2." >&2
  echo "build.sh: libcorrnative.so NOT built; everything except the optimized path still works." >&2
  exit 3
fi
OBJ="$(mktemp -d)"
trap 'rm -rf "$OBJ"' EXIT

COMMON="-O3 $ARCH -funroll-loops -fPIC -Wall"
KERNEL="$COMMON -fopenmp -mno-avx512f -fno-tree-vectorize -frounding-math -DUSE_OMP"
# warning-only flags (no effect on the generated code): gcc does not implement the FENV_ACCESS pragma
# (-frounding-math does that job), and the one-line loops in the kernel macros trip two heuristics
KERNEL="$KERNEL -Wno-unknown-pragmas -Wno-misleading-indentation -Wno-maybe-uninitialized"

for f in cparse statidx native native_tensor; do
  "$CC" $COMMON -c "$HERE/$f.c" -I"$HERE" -o "$OBJ/$f.o"
done
for f in tensor_ip ckernel; do
  "$CC" $KERNEL -c "$HERE/$f.c" -I"$HERE" -o "$OBJ/$f.o"
done
"$CC" -shared -fopenmp -o "$HERE/libcorrnative.so" "$OBJ"/*.o -lm
echo "built $HERE/libcorrnative.so ($(stat -c %s "$HERE/libcorrnative.so") bytes, $("$CC" -dumpversion))"
