#!/usr/bin/env bash
# Build every native component of CorrBound. Idempotent; run from anywhere
# (it cd's to the repo root). Nothing is installed system-wide.
#
#   1. HiGHS LP solver (shared lib)       -> third_party/HiGHS/build/lib/libhighs.so
#        * if $HIGHS_ROOT is set and holds a built tree ({highs,src}/Highs.h +
#          build/lib/libhighs.so) it is used as-is;
#        * otherwise HiGHS $HIGHS_TAG (default v1.7.2 = the version used for the
#          paper) is cloned from https://github.com/ERGO-Code/HiGHS into
#          third_party/HiGHS and built with CMake (Release, BUILD_SHARED_LIBS=ON).
#   2. nlohmann/json headers              -> third_party/nlohmann/json.hpp
#        vendored in the repo: nlohmann/json v3.12.0 (MIT), multi-header layout
#        (json.hpp + detail/ + thirdparty/), include dir = third_party/.
#        If missing, the v3.12.0 amalgamated single header is downloaded.
#   3. C++ LP timing runner               -> src/corrbound/cpp_solver/corrbound_parallel/build/corrbound_parallel
#   4. LpFlow Cython extension (flow bound, cyclic queries / Fig 2)
#                                         -> src/corrbound/LpFlow/flow_bound_wrapper*.so
#        uses $PYTHON, else .venv/bin/python, else python3 on PATH (needs cython, numpy, setuptools).
#
# Usage: scripts/build_cpp.sh [--only highs,json,runner,lpflow] [--skip-lpflow] [--clean] [-h]
# Env:   HIGHS_ROOT, HIGHS_TAG (v1.7.2), PYTHON, JOBS (min(nproc, 8, MemAvailable/0.5 GB)),
#        CORRBOUND_CC (/usr/bin/gcc), CORRBOUND_CXX (/usr/bin/g++)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER_PWD="$PWD"
cd "$REPO_ROOT"

HIGHS_REPO_URL="https://github.com/ERGO-Code/HiGHS.git"
HIGHS_TAG="${HIGHS_TAG:-v1.7.2}"
NLOHMANN_VERSION="v3.12.0"
NLOHMANN_URL="https://github.com/nlohmann/json/releases/download/${NLOHMANN_VERSION}/json.hpp"
# default: min(nproc, 8, MemAvailable / 0.5 GB) -- a HiGHS compile job peaks at ~0.4 GB; measured peak of the
# whole build: 2.8 GB with 8 jobs (49 s), 4.5 GB with 16 (38 s), 6.4-9.6 GB with 48
_jobs=$(nproc 2>/dev/null || echo 4); [ "$_jobs" -gt 8 ] && _jobs=8
_memjobs=$(awk '/^MemAvailable:/ {print int($2 / 524288)}' /proc/meminfo 2>/dev/null)
if [ -n "$_memjobs" ] && [ "$_memjobs" -lt "$_jobs" ]; then _jobs=$_memjobs; fi
[ "$_jobs" -lt 1 ] && _jobs=1
JOBS="${JOBS:-$_jobs}"
RUNNER_DIR="$REPO_ROOT/src/corrbound/cpp_solver/corrbound_parallel"
LPFLOW_DIR="$REPO_ROOT/src/corrbound/LpFlow"

# Debian system compilers (the conda toolchain on some hosts links a newer libstdc++).
pick() { for c in "$@"; do if command -v "$c" >/dev/null 2>&1; then command -v "$c"; return 0; fi; done; return 1; }
# CC/CXX from the environment are NOT used on purpose: an activated conda env
# exports CC/CXX (its own gcc), CFLAGS/CXXFLAGS/LDFLAGS (-march=nocona,
# -rpath <conda>/lib, ...) and CMAKE_PREFIX_PATH, which CMake/setuptools would
# silently pick up. Override the compilers with CORRBOUND_CC / CORRBOUND_CXX.
CC="${CORRBOUND_CC:-$(pick /usr/bin/gcc gcc)}"
CXX="${CORRBOUND_CXX:-$(pick /usr/bin/g++ g++)}"
export CC CXX
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CPP AR LD NM CMAKE_PREFIX_PATH CMAKE_ARGS
# Resolve cmake/python with the caller's PATH, then put the compiler's directory
# first: gcc's collect2 runs the first `ld` on PATH (conda ships an older one).
CMAKE="$(pick cmake)" || { echo "[build_cpp] ERROR: cmake not found" >&2; exit 1; }
if [[ -n "${PYTHON:-}" ]]; then PY="$PYTHON"
elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then PY="$REPO_ROOT/.venv/bin/python"
else PY="$(pick python3 python || true)"; fi
export PATH="$(dirname "$CXX"):$PATH"

STEPS="highs,json,runner,lpflow"
CLEAN=0
usage() { sed -n '2,22p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
while [[ $# -gt 0 ]]; do
    case "$1" in
        --only) STEPS="$2"; shift 2 ;;
        --skip-lpflow) STEPS="${STEPS//lpflow/}"; shift ;;
        --clean) CLEAN=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "unknown argument: $1 (see --help)" >&2; exit 2 ;;
    esac
done
want() { [[ ",$STEPS," == *",$1,"* ]]; }
log() { printf '\n[build_cpp] %s\n' "$*"; }
die() { printf '[build_cpp] ERROR: %s\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- 1. HiGHS
highs_include_dir() {  # HiGHS >= 1.10 keeps headers in highs/, older releases in src/
    if [[ -f "$1/highs/Highs.h" ]]; then echo "$1/highs"
    elif [[ -f "$1/src/Highs.h" ]]; then echo "$1/src"
    else return 1; fi
}
highs_is_built() { highs_include_dir "$1" >/dev/null && [[ -f "$1/build/HConfig.h" ]] && ls "$1"/build/lib/libhighs.so* >/dev/null 2>&1; }

resolve_highs() {
    if [[ -n "${HIGHS_ROOT:-}" ]]; then
        local abs; abs="$(cd "$CALLER_PWD" && cd "$HIGHS_ROOT" 2>/dev/null && pwd)" || die "HIGHS_ROOT=$HIGHS_ROOT does not exist"
        HIGHS_ROOT="$abs"
        highs_is_built "$HIGHS_ROOT" || die "HIGHS_ROOT=$HIGHS_ROOT is not a built HiGHS tree (need highs/Highs.h or src/Highs.h, build/HConfig.h, build/lib/libhighs.so)"
        HIGHS_SOURCE="HIGHS_ROOT (pre-built)"
    else
        HIGHS_ROOT="$REPO_ROOT/third_party/HiGHS"
        HIGHS_SOURCE="third_party/HiGHS ($HIGHS_TAG)"
    fi
    export HIGHS_ROOT
}

build_highs() {
    if [[ "$HIGHS_SOURCE" == "HIGHS_ROOT (pre-built)" ]]; then
        log "HiGHS: using pre-built HIGHS_ROOT=$HIGHS_ROOT"; return
    fi
    if highs_is_built "$HIGHS_ROOT"; then
        log "HiGHS: already built in $HIGHS_ROOT (delete third_party/HiGHS to rebuild)"; return
    fi
    if [[ ! -d "$HIGHS_ROOT/.git" ]]; then
        log "HiGHS: cloning $HIGHS_REPO_URL @ $HIGHS_TAG -> $HIGHS_ROOT"
        rm -rf "$HIGHS_ROOT"
        git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$HIGHS_TAG" "$HIGHS_REPO_URL" "$HIGHS_ROOT"
    fi
    local have_tag; have_tag="$(git -C "$HIGHS_ROOT" describe --tags --exact-match 2>/dev/null || echo unknown)"
    [[ "$have_tag" == "$HIGHS_TAG" ]] || echo "[build_cpp] WARNING: third_party/HiGHS is at '$have_tag', expected $HIGHS_TAG" >&2
    log "HiGHS: configuring + building (Release, shared, $JOBS jobs; takes a few minutes)"
    rm -rf "$HIGHS_ROOT/build"
    "$CMAKE" -S "$HIGHS_ROOT" -B "$HIGHS_ROOT/build" \
        -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DBUILD_TESTING=OFF -DBUILD_EXAMPLES=OFF -DZLIB=OFF \
        -DCMAKE_C_COMPILER="$CC" -DCMAKE_CXX_COMPILER="$CXX" > "$HIGHS_ROOT/build.log" 2>&1 \
        || { tail -30 "$HIGHS_ROOT/build.log"; die "HiGHS cmake configure failed (log: $HIGHS_ROOT/build.log)"; }
    "$CMAKE" --build "$HIGHS_ROOT/build" -j "$JOBS" >> "$HIGHS_ROOT/build.log" 2>&1 \
        || { tail -30 "$HIGHS_ROOT/build.log"; die "HiGHS build failed (log: $HIGHS_ROOT/build.log)"; }
    highs_is_built "$HIGHS_ROOT" || die "HiGHS build finished but build/lib/libhighs.so is missing"
}

# ---------------------------------------------------------------- 2. nlohmann/json
ensure_json() {
    local hdr="$REPO_ROOT/third_party/nlohmann/json.hpp"
    if [[ ! -f "$hdr" ]]; then
        log "nlohmann/json: not vendored, downloading $NLOHMANN_VERSION single header"
        mkdir -p "$(dirname "$hdr")"
        curl -fsSL "$NLOHMANN_URL" -o "$hdr" || die "could not download $NLOHMANN_URL"
    fi
    JSON_VERSION="$(grep -m1 -o 'version [0-9.]*' "$hdr" | cut -d' ' -f2)"
    log "nlohmann/json: $hdr (version $JSON_VERSION)"
}

# ---------------------------------------------------------------- 3. C++ LP runner
build_runner() {
    local bdir="$RUNNER_DIR/build"
    if [[ $CLEAN == 1 ]]; then rm -rf "$bdir"; fi
    # Re-configure from scratch when the HiGHS tree or the compiler changed.
    cached() { sed -n "s/^$1:[A-Z]*=//p" "$bdir/CMakeCache.txt"; }
    if [[ -f "$bdir/CMakeCache.txt" ]] && { [[ "$(cached HIGHS_ROOT)" != "$HIGHS_ROOT" ]] || [[ "$(cached CMAKE_CXX_COMPILER)" != "$CXX" ]]; }; then
        rm -rf "$bdir"
    fi
    log "corrbound_parallel: building against HiGHS at $HIGHS_ROOT"
    "$CMAKE" -S "$RUNNER_DIR" -B "$bdir" -DCMAKE_BUILD_TYPE=Release -DHIGHS_ROOT="$HIGHS_ROOT" \
        -DCMAKE_CXX_COMPILER="$CXX" > "$bdir.log" 2>&1 \
        || { tail -30 "$bdir.log"; die "corrbound_parallel configure failed (log: $bdir.log)"; }
    "$CMAKE" --build "$bdir" -j "$JOBS" >> "$bdir.log" 2>&1 \
        || { tail -30 "$bdir.log"; die "corrbound_parallel build failed (log: $bdir.log)"; }
    "$bdir/corrbound_parallel" --help > /dev/null || die "corrbound_parallel does not run (libhighs.so not found?)"
    RUNNER_BIN="$bdir/corrbound_parallel"
}

# ---------------------------------------------------------------- 4. LpFlow (Cython)
build_lpflow() {
    local py="$PY"
    [[ -n "$py" ]] || die "no python found for the LpFlow build (set PYTHON=...)"
    "$py" -c "import Cython, numpy, setuptools" 2>/dev/null \
        || die "$py lacks cython/numpy/setuptools (run scripts/setup_env.sh first, or set PYTHON=...)"
    if [[ $CLEAN == 1 ]]; then rm -rf "$LPFLOW_DIR/build" "$LPFLOW_DIR"/flow_bound_wrapper*.so "$LPFLOW_DIR/flow_bound_wrapper.cpp"; fi
    log "LpFlow: building Cython extension with $py"
    ( cd "$LPFLOW_DIR" && LDSHARED="$CC -shared" LDCXXSHARED="$CXX -shared" \
        "$py" setup.py build_ext --inplace > "$LPFLOW_DIR/build.log" 2>&1 ) \
        || { tail -30 "$LPFLOW_DIR/build.log"; die "LpFlow build failed (log: $LPFLOW_DIR/build.log)"; }
    ( cd "$LPFLOW_DIR" && "$py" -c "from flow_bound_wrapper import py_flow_bound" ) \
        || die "LpFlow extension built but does not import"
    LPFLOW_SO="$(ls "$LPFLOW_DIR"/flow_bound_wrapper*.so | head -1)"
}

# ---------------------------------------------------------------- main
T0=$SECONDS
resolve_highs
want highs && build_highs
if want runner || want lpflow; then highs_is_built "$HIGHS_ROOT" || die "HiGHS not built at $HIGHS_ROOT (run without --only, or set HIGHS_ROOT)"; fi
want json && ensure_json
want runner && { [[ -f third_party/nlohmann/json.hpp ]] || ensure_json; build_runner; }
want lpflow && build_lpflow

log "done in $((SECONDS - T0)) s. Built:"
HIGHS_LIB="$(ls "$HIGHS_ROOT"/build/lib/libhighs.so 2>/dev/null || true)"
HIGHS_VER="$(grep -o 'HIGHS_VERSION_\(MAJOR\|MINOR\|PATCH\) [0-9]*' "$HIGHS_ROOT/build/HConfig.h" 2>/dev/null | awk '{print $2}' | paste -sd. || true)"
printf '  %-20s %s\n' "HiGHS ${HIGHS_VER:-?}" "${HIGHS_LIB:-<not built>}  [$HIGHS_SOURCE]"
want json    && printf '  %-20s %s\n' "nlohmann/json ${JSON_VERSION:-?}" "$REPO_ROOT/third_party/nlohmann/json.hpp"
want runner  && printf '  %-20s %s\n' "LP runner" "$RUNNER_BIN"
want lpflow  && printf '  %-20s %s\n' "LpFlow extension" "$LPFLOW_SO"
echo "  (runner and LpFlow carry an RPATH to $HIGHS_ROOT/build/lib; no LD_LIBRARY_PATH needed)"
