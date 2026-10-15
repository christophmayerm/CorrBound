#!/usr/bin/env python3
"""Run the CorrBound-s (sketch) experiments.

  Fig 1 / Table 1 (GIP part) / Table 2 (CorrBound-s row):
    python scripts/run_sketches.py                        # STATS 5x512 + JOBlight 5x4096 (paper settings)
    python scripts/run_sketches.py --benchmark stats --quick
    python scripts/run_sketches.py --reuse-sketches       # keep the sketches in output/sketches (same rows/cols/seed)
  Table 1 GIP (gip_time_corrbound_s_*.json), the paper's method: per query, the summed timers around the sketch inner
  products of all its 2-/3-way joins (matrix lookup + torch arithmetic), one call per query; a NumPy kernel-only time
  is kept as numpy_kernel, see benchmarks/experiments/accuracy_acyclic.py.
  Fig 3 (STATS, inputs pre-filtered by the predicates; no torch needed):
    python scripts/run_sketches.py --prefiltered --bins 10000       # what Fig 3 plots for CorrBound-s
    python scripts/run_sketches.py --prefiltered --bins 1000 10000 100000 1000000

Each experiment runs benchmarks/experiments/accuracy_acyclic.py in its own process (the corrbound
modules read CORRBOUND_MODE/BENCHMARK at import time; they are set there).

Durations: STATS ~3.5 min, JOBlight ~2 min (the sketch build dominates), --prefiltered ~30 s per bins value.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "benchmarks" / "experiments" / "accuracy_acyclic.py"
DEFAULT_COLS = {"joblight": 4096, "stats": 512}


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def run(cmd: list[str]) -> int:
    print("[run_sketches] $ " + " ".join(rel(Path(c)) if c.startswith(str(REPO)) else c for c in cmd), flush=True)
    t0 = time.perf_counter()
    rc = subprocess.call(cmd, cwd=REPO)
    print(f"[run_sketches] exit {rc} after {time.perf_counter() - t0:.1f} s", flush=True)
    return rc


def sketch_deps_ok() -> bool:
    return subprocess.call([sys.executable, "-c", "import torch, kwisehash"], stderr=subprocess.DEVNULL) == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog=__doc__.split("\n", 1)[1],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", choices=["joblight", "stats", "all"], default=None,
                    help="default: all for Fig 1, stats for --prefiltered")
    ap.add_argument("--prefiltered", action="store_true", help="Fig 3 setting (inputs pre-filtered by the predicates)")
    ap.add_argument("--bins", type=int, nargs="+", default=[10000], help="--prefiltered: sketch bins (Fig 3: 10000)")
    ap.add_argument("--cols", type=int, default=None, help="Fig 1: sketch columns (default 4096 JOBlight, 512 STATS)")
    ap.add_argument("--results-dir", default="results/reproduced")
    ap.add_argument("--quick", action="store_true", help="first 10 queries only (the sketches are still built in full)")
    ap.add_argument("--seed", type=int, default=0, help="hash seed (default 0; -1 = no fixed seed)")
    ap.add_argument("--repeats", type=int, default=3, help="Python/torch GIP time (informational): best of N (default 3)")
    ap.add_argument("--kernel-n-best", type=int, default=10, help="NumPy kernel-only GIP time (numpy_kernel entry): best of N (default 10)")
    ap.add_argument("--reuse-sketches", action="store_true",
                    help="do not rebuild the sketches if output/sketches holds them with the same rows/cols/seed "
                         "(the Table 2 sketch build time of an earlier run is kept)")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch/OpenMP threads (default 0: torch's default, as in the paper's runs)")
    ap.add_argument("--allow-missing-deps", action="store_true",
                    help="exit 0 with a warning if torch/kwisehash are missing (figures then use results/paper)")
    args = ap.parse_args()

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    res = Path(args.results_dir) if Path(args.results_dir).is_absolute() else REPO / args.results_dir
    rc_all = 0

    if args.prefiltered:
        benches = ["stats", "joblight"] if args.benchmark == "all" else [args.benchmark or "stats"]
        for b in benches:
            cmd = [sys.executable, str(EXP), "--mode", "prefiltered", "--benchmark", b, "--results-dir", str(res),
                   "--bins", *map(str, args.bins)] + (["--quick"] if args.quick else [])
            rc_all |= run(cmd)
        return rc_all

    benches = ["stats", "joblight"] if args.benchmark in (None, "all") else [args.benchmark]
    if not sketch_deps_ok():
        msg = ("[run_sketches] torch/kwisehash not installed -> CorrBound-s (Fig 1, Tables 1-2) NOT run.\n"
               "  Install with scripts/setup_sketches.sh; until then figures/tables use results/paper for CorrBound-s.")
        print(msg, file=sys.stderr)
        return 0 if args.allow_missing_deps else 2
    for b in benches:
        cols = args.cols or DEFAULT_COLS[b]
        cmd = [sys.executable, str(EXP), "--benchmark", b, "--rows", "5", "--cols", str(cols), "--results-dir", str(res),
               "--seed", str(args.seed), "--repeats", str(args.repeats), "--threads", str(args.threads),
               "--kernel-n-best", str(args.kernel_n_best)]
        cmd += ["--quick"] if args.quick else []
        cmd += ["--reuse-sketches"] if args.reuse_sketches else []
        rc_all |= run(cmd)
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
