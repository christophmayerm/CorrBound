#!/usr/bin/env bash
# Install the OPTIONAL dependencies of CorrBound-s (Fast-AMS sketches, CORRBOUND_MODE=sketches)
# into the project venv:
#   1. CPU PyTorch  (torch==2.5.1 from https://download.pytorch.org/whl/cpu)
#   2. kwisehash    (k-wise independent hash functions; a PyTorch C++ extension that is part of
#                    UC Irvine's fast-multi-join-sketch code, Heddes et al., SIGMOD 2024,
#                    https://github.com/mikeheddes/fast-multi-join-sketch). It is NOT on PyPI and
#                    its license is non-commercial ("Commercial reservation"), so it is NOT vendored
#                    in this repo: this script clones it from GitHub (pinned commit) and builds it.
#
# Usage: scripts/setup_sketches.sh [--kwisehash-src DIR] [--skip-torch] [--force] [-h|--help]
#   --kwisehash-src DIR  use a local checkout instead of cloning (either the fast-multi-join-sketch
#                        repo root or its kwisehash/ sub-directory; it is copied, never modified)
#   --skip-torch         do not (re)install torch
#   --force              rebuild kwisehash even if it already imports
# Env overrides: VENV_DIR (default <repo>/.venv), KWISEHASH_SRC (same as --kwisehash-src),
#   FMJS_REPO (git URL), FMJS_COMMIT (default c66c1486679f6eea4f78d703550050a83153360b),
#   CORRBOUND_CC / CORRBOUND_CXX (default /usr/bin/gcc, /usr/bin/g++)
# Needs: git (unless --kwisehash-src), a C++17 compiler, Python headers. ~2-4 min (torch download
# ~200 MB + a ~1 min C++ compile). Idempotent. The clone/build lives in build/fast-multi-join-sketch
# (git-ignored).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
PY="$VENV_DIR/bin/python"
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
TORCH_VERSION="2.5.1"
FMJS_REPO="${FMJS_REPO:-https://github.com/mikeheddes/fast-multi-join-sketch.git}"
FMJS_COMMIT="${FMJS_COMMIT:-c66c1486679f6eea4f78d703550050a83153360b}"
KWISEHASH_SRC="${KWISEHASH_SRC:-}"
SKIP_TORCH=0
FORCE=0

while [ $# -gt 0 ]; do
  case "$1" in
    --kwisehash-src) KWISEHASH_SRC="$2"; shift ;;
    --kwisehash-src=*) KWISEHASH_SRC="${1#*=}" ;;
    --skip-torch) SKIP_TORCH=1 ;;
    --force) FORCE=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

[ -x "$PY" ] || { echo "[setup_sketches] $PY not found: run scripts/setup_env.sh first" >&2; exit 1; }
cd "$REPO_ROOT"

if command -v uv >/dev/null 2>&1; then
  PIP=(uv pip install --python "$PY")
  KW_INSTALL=(uv pip install --python "$PY" --no-build-isolation --reinstall --no-deps)
else
  PIP=("$PY" -m pip install --quiet)
  KW_INSTALL=("$PY" -m pip install --quiet --no-build-isolation --force-reinstall --no-deps)
fi

# ---- 1. torch (CPU) -------------------------------------------------------------------------
if [ "$SKIP_TORCH" = 0 ]; then
  if "$PY" -c "import torch, sys; sys.exit(0 if torch.__version__.startswith('$TORCH_VERSION') else 1)" 2>/dev/null; then
    echo "[setup_sketches] torch $("$PY" -c 'import torch; print(torch.__version__)') already installed"
  else
    echo "[setup_sketches] installing torch==$TORCH_VERSION (CPU) from $TORCH_INDEX"
    "${PIP[@]}" --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION"
  fi
fi
"$PY" -c "import torch" || { echo "[setup_sketches] torch is not importable" >&2; exit 1; }

# ---- 2. kwisehash ---------------------------------------------------------------------------
if [ "$FORCE" = 0 ] && "$PY" -c "import torch, kwisehash; kwisehash.KWiseHash(2, k=2)" 2>/dev/null; then
  echo "[setup_sketches] kwisehash already installed: $("$PY" -c 'import kwisehash; print(kwisehash.__file__)')"
  exit 0
fi

BUILD_ROOT="$REPO_ROOT/build/fast-multi-join-sketch"
if [ -n "$KWISEHASH_SRC" ]; then
  [ -d "$KWISEHASH_SRC" ] || { echo "[setup_sketches] --kwisehash-src $KWISEHASH_SRC is not a directory" >&2; exit 1; }
  [ -f "$KWISEHASH_SRC/kwisehash/setup.py" ] && KWISEHASH_SRC="$KWISEHASH_SRC/kwisehash"
  [ -f "$KWISEHASH_SRC/setup.py" ] || { echo "[setup_sketches] no setup.py in $KWISEHASH_SRC" >&2; exit 1; }
  echo "[setup_sketches] using local kwisehash source $KWISEHASH_SRC (copied to $BUILD_ROOT)"
  rm -rf "$BUILD_ROOT"
  mkdir -p "$BUILD_ROOT"
  cp -r "$KWISEHASH_SRC" "$BUILD_ROOT/kwisehash"
  rm -rf "$BUILD_ROOT/kwisehash/build" "$BUILD_ROOT/kwisehash/"*.egg-info
  # keep the license next to the copied source (license condition 2)
  [ -f "$KWISEHASH_SRC/../LICENSE" ] && cp "$KWISEHASH_SRC/../LICENSE" "$BUILD_ROOT/LICENSE"
else
  if [ ! -d "$BUILD_ROOT/.git" ]; then
    rm -rf "$BUILD_ROOT"
    mkdir -p "$(dirname "$BUILD_ROOT")"
    echo "[setup_sketches] cloning $FMJS_REPO"
    git clone --quiet "$FMJS_REPO" "$BUILD_ROOT"
  fi
  git -C "$BUILD_ROOT" fetch --quiet origin || true
  git -C "$BUILD_ROOT" checkout --quiet "$FMJS_COMMIT"
  git -C "$BUILD_ROOT" clean -fdxq kwisehash
  echo "[setup_sketches] fast-multi-join-sketch at $(git -C "$BUILD_ROOT" rev-parse HEAD)"
fi
SRC="$BUILD_ROOT/kwisehash"

# Compiler: plain Debian gcc (the user's shell may export conda compiler settings that break the
# build, see scripts/build_cpp.sh).
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS CMAKE_PREFIX_PATH || true
export CC="${CORRBOUND_CC:-/usr/bin/gcc}"
export CXX="${CORRBOUND_CXX:-/usr/bin/g++}"
[ -x "$CXX" ] || { CC=gcc; CXX=g++; }
export PATH="$(dirname "$(command -v "$CXX")"):$PATH"

# kwisehash's setup.py links "-lomp" (LLVM OpenMP). Debian/gcc only ship libgomp, which exports the
# same GOMP_* / omp_* symbols that gcc's -fopenmp code needs (and is the runtime torch itself uses).
# If no libomp.so is visible to the linker, point -lomp at libgomp via a shim directory.
LIBOMP="$("$CXX" -print-file-name=libomp.so)"
if [ "$LIBOMP" = "libomp.so" ]; then
  SHIM="$BUILD_ROOT/omp_shim"
  mkdir -p "$SHIM"
  ln -sf "$("$CXX" -print-file-name=libgomp.so)" "$SHIM/libomp.so"
  export LIBRARY_PATH="$SHIM${LIBRARY_PATH:+:$LIBRARY_PATH}"
  echo "[setup_sketches] no libomp.so found: linking -lomp against libgomp ($SHIM)"
fi

echo "[setup_sketches] building kwisehash with $CXX (log: $BUILD_ROOT/build.log)"
export MAX_JOBS="${MAX_JOBS:-8}"
"$PY" -c "import setuptools" 2>/dev/null || "${PIP[@]}" setuptools
if ! (cd "$SRC" && "${KW_INSTALL[@]}" "$SRC") >"$BUILD_ROOT/build.log" 2>&1; then
  tail -30 "$BUILD_ROOT/build.log" >&2
  echo "[setup_sketches] kwisehash build FAILED (see $BUILD_ROOT/build.log)" >&2
  exit 1
fi

cd "$REPO_ROOT"
"$PY" - <<'PY'
import torch, kwisehash
torch.manual_seed(0)
h = kwisehash.KWiseHash(5, k=4)
s = h.sign(torch.arange(10, dtype=torch.long))
b = kwisehash.KWiseHash(5, k=2).bin(torch.arange(10, dtype=torch.long), 512)
assert s.shape == (5, 10) and set(s.unique().tolist()) <= {-1, 1}, s
assert b.shape == (5, 10) and int(b.min()) >= 0 and int(b.max()) < 512, b
print(f"[setup_sketches] OK: torch {torch.__version__}, kwisehash {kwisehash.__version__} ({kwisehash.__file__})")
PY
