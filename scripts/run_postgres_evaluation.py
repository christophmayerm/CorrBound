#!/usr/bin/env python3
"""PostgreSQL end-to-end evaluation (paper Fig 5 + Table 3).

Thin CLI wrapper around benchmarks/experiments/evaluation_time.py. Run from the repo root:

  .venv/bin/python scripts/run_postgres_evaluation.py --quick              # smoke test, minutes
  .venv/bin/python scripts/run_postgres_evaluation.py --num-runs 3         # full: 70 q x 4 methods x 3 runs, 1-3 h

Connection: PGHOST / PGPORT / PGDATABASE / PGUSER / PGPASSWORD (defaults localhost / 5432 /
imdb / libpq default user), or --host/--port/--dbname/--user. See docs/POSTGRES.md.
"""

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
os.environ.setdefault("CORRBOUND_MODE", "lpbound")
os.environ.setdefault("BENCHMARK", "joblight")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from benchmarks.experiments.evaluation_time import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
