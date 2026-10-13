#!/usr/bin/env python
"""Fig 2 / Table 2 (SM column): CorrBound-e and LpBound on the 400 cyclic DBLP
subgraph-matching queries. Thin CLI wrapper around benchmarks/experiments/accuracy_cyclic.py
(same options; run with --help for details).

Examples (repo root):
  .venv/bin/python scripts/run_cyclic.py --mode corrbound_e            # ~10 min, GLOP
  .venv/bin/python scripts/run_cyclic.py --mode lpbound                # ~2 min, LpFlow flow bound
  .venv/bin/python scripts/run_cyclic.py --mode lpbound --solver glop  # polymatroid LP (not in the paper)
  .venv/bin/python scripts/run_cyclic.py --mode corrbound_e --quick 10
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CORRBOUND_MODE", "lpbound")
os.environ.setdefault("BENCHMARK", "sm")

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from benchmarks.experiments.accuracy_cyclic import main  # noqa: E402

if __name__ == "__main__":
    main()
