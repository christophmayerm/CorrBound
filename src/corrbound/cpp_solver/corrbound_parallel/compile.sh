#!/usr/bin/env bash
# Build the C++ LP timing runner (build/corrbound_parallel). Thin wrapper around
# the repo-level build script, which also builds HiGHS if needed.
# Usage: ./compile.sh [--clean]   (env: HIGHS_ROOT to use a pre-built HiGHS)
set -euo pipefail
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)/scripts/build_cpp.sh" --only highs,json,runner "$@"
