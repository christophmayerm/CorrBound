"""Table 1 LP build+solve timing (C++ HiGHS runner, all subqueries of a query in parallel).

Thin wrapper around scripts/run_lp_timing.py (same arguments); the LPs must first be exported with
scripts/export_lps.py. The full Table 1 driver (GIP + LP export + LP timing + Table 1 lines) is
scripts/run_estimation_paper.py.

  .venv/bin/python -m benchmarks.experiments.estimation_time --benchmark joblight --variant corrbound_d
  .venv/bin/python -m benchmarks.experiments.estimation_time --help
"""

import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "scripts"))

from run_lp_timing import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
