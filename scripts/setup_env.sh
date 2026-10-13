#!/usr/bin/env bash
# Create the project virtualenv (.venv, Python 3.11) and install the pinned dependencies.
#
# Usage: scripts/setup_env.sh [--with-sketches] [--recreate] [-h|--help]
#   --with-sketches  also install CPU torch (only needed for CorrBound-s, CORRBOUND_MODE=sketches)
#   --recreate       delete and recreate .venv
# Env overrides: VENV_DIR (default <repo>/.venv); BASE_PYTHON, the Python 3.11 that creates the venv when uv
#   is not installed (default python3.11; PYTHON is accepted too when this script is run directly, but for
#   ./reproduce.sh PYTHON means an interpreter that already has the requirements -- use BASE_PYTHON there)
#
# Prefers `uv` (fast); falls back to `python3.11 -m venv` + pip. Idempotent.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${VENV_DIR:-$REPO_ROOT/.venv}"
PYTHON="${BASE_PYTHON:-${PYTHON:-python3.11}}"   # the base interpreter (see the header)
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
TORCH_VERSION="2.5.1"
WITH_SKETCHES=0
RECREATE=0

for arg in "$@"; do
  case "$arg" in
    --with-sketches) WITH_SKETCHES=1 ;;
    --recreate) RECREATE=1 ;;
    -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

cd "$REPO_ROOT"
[ "$RECREATE" = 1 ] && rm -rf "$VENV_DIR"

# reuse an existing venv only if it is Python 3.11
if [ -x "$VENV_DIR/bin/python" ] && ! "$VENV_DIR/bin/python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 11))'; then
  echo "[setup_env] existing $VENV_DIR is not Python 3.11 -> recreating"
  rm -rf "$VENV_DIR"
fi

if command -v uv >/dev/null 2>&1; then
  echo "[setup_env] using $(uv --version)"
  [ -x "$VENV_DIR/bin/python" ] || uv venv --python 3.11 "$VENV_DIR"
  PIP=(uv pip install --python "$VENV_DIR/bin/python")
else
  echo "[setup_env] uv not found, using $PYTHON -m venv + pip"
  if [ ! -x "$VENV_DIR/bin/python" ]; then
    if ! command -v "$PYTHON" >/dev/null 2>&1; then
      echo "[setup_env] ERROR: '$PYTHON' not found. This package needs Python 3.11 with venv and headers. Either" >&2
      echo "[setup_env]   - install it (Debian/Ubuntu: python3.11 python3.11-venv python3.11-dev; Ubuntu 24.04: deadsnakes PPA), or" >&2
      echo "[setup_env]   - install uv (https://github.com/astral-sh/uv), which downloads Python 3.11 itself, or" >&2
      echo "[setup_env]   - set BASE_PYTHON=/path/to/python3.11 (for this script and for ./reproduce.sh), or use Docker (README Option A)." >&2
      exit 2
    fi
    "$PYTHON" -m venv "$VENV_DIR"
  fi
  "$VENV_DIR/bin/python" -m pip install --quiet --upgrade pip
  PIP=("$VENV_DIR/bin/python" -m pip install --quiet)
  echo "[setup_env] installing the pinned requirements with pip: 1-4 min, no output until done"
fi

"${PIP[@]}" -r requirements.txt
# editable install of the corrbound package (src layout); PYTHONPATH=src works as well
"${PIP[@]}" --no-deps -e .

if [ "$WITH_SKETCHES" = 1 ]; then
  "${PIP[@]}" --index-url "$TORCH_INDEX" "torch==$TORCH_VERSION"
  echo "[setup_env] NOTE: CorrBound-s also needs 'kwisehash' (torch C++ extension, not on PyPI)."
fi

"$VENV_DIR/bin/python" - <<'PY'
import sys, importlib
print("python", sys.version.split()[0], sys.executable)
for m in ["duckdb", "numpy", "scipy", "pandas", "ortools", "sqlparse", "matplotlib", "seaborn", "Cython", "psycopg2", "joblib", "torch"]:
    try:
        mod = importlib.import_module(m)
        print(f"  {m:12s} {getattr(mod, '__version__', '?')}")
    except ImportError:
        print(f"  {m:12s} (not installed)")
import corrbound  # noqa: F401
print("corrbound package importable from", corrbound.__path__[0] if hasattr(corrbound, "__path__") else "?")
PY
echo "[setup_env] done: $VENV_DIR/bin/python"
