#!/usr/bin/env python3
"""Run the CorrBound-s (sketch) experiments and compare them with the paper.

  Fig 1 / Table 1 (GIP part) / Table 2 (CorrBound-s row):
    python scripts/run_sketches.py                        # STATS 5x512 + JOBlight 5x4096 (paper settings)
    python scripts/run_sketches.py --benchmark stats --quick
    python scripts/run_sketches.py --reuse-sketches       # keep the sketches in output/sketches (same rows/cols/seed)
  Table 1 GIP (gip_time_corrbound_s_*.json): kernel-only time of the sketch inner products of all 2-/3-way joins of a
  query (the matrices are looked up first, untimed; one NumPy batch call, best of --kernel-n-best warm calls; checked to
  equal the torch estimates), see benchmarks/experiments/accuracy_acyclic.py.
  Fig 3 (STATS, inputs pre-filtered by the predicates; no torch needed):
    python scripts/run_sketches.py --prefiltered --bins 10000       # what Fig 3 plots for CorrBound-s
    python scripts/run_sketches.py --prefiltered --bins 1000 10000 100000 1000000
  Only (re-)compare existing outputs with results/paper:
    python scripts/run_sketches.py --compare-only [--prefiltered]

Each experiment runs benchmarks/experiments/accuracy_acyclic.py in its own process (the corrbound
modules read CORRBOUND_MODE/BENCHMARK at import time; they are set there). After a run, the outputs are
compared with results/paper and a summary is written next to them:
  results/reproduced/accuracy_acyclic/<bench>/corrbound_s_<bench>_r5_c<cols>_vs_paper.json
  results/reproduced/sketch_prefiltered/<bench>/corrbound_s_<bench>_r5_c<bins>_vs_paper.json
The sketches of Fig 1 are randomized (hash seeds): the comparison therefore reports the distribution of
|log2(ours/paper)| per query and the estimation-error quantiles (the boxplot statistics), not equality.
The Fig 3 path is deterministic (it consumes the shipped UCISketch sub-query estimates) and must match
the paper to ~1e-12.

Durations on the (loaded) development machine: STATS ~3.5 min, JOBlight ~2 min (the sketch build
dominates), --prefiltered ~30 s per bins value. See docs/SKETCHES.md.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
EXP = REPO / "benchmarks" / "experiments" / "accuracy_acyclic.py"
DEFAULT_COLS = {"joblight": 4096, "stats": 512}
# paper values (CorrBound.pdf Table 1 / Table 2), also in results/paper/paper_numbers.json
PAPER = {
    "joblight": {"gip_ms": 1.9, "precompute_s": 64.10, "space_mb": 57.24},
    "stats": {"gip_ms": 1.08, "precompute_s": 90.38, "space_mb": 71.41},
}


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def quantiles(xs: list[float], qs=(0.0, 0.25, 0.5, 0.75, 0.9, 1.0)) -> dict:
    s = sorted(xs)
    out = {}
    for q in qs:
        pos = q * (len(s) - 1)
        lo, hi = math.floor(pos), math.ceil(pos)
        out[f"q{int(q * 100)}"] = s[lo] + (s[hi] - s[lo]) * (pos - lo) if s else float("nan")
    return out


def load_est(path: Path) -> dict[int, float]:
    import pandas as pd

    df = pd.read_csv(path)
    col = [c for c in df.columns if c.endswith("_Estimate")][0]
    return {int(q): float(v) for q, v in zip(df["QueryID"], df[col])}


def compare(ours_path: Path, paper_path: Path, truth_path: Path, out_json: Path, extra: dict | None = None) -> dict:
    ours, paper, truth = load_est(ours_path), load_est(paper_path), load_est(truth_path)
    qids = sorted(set(ours) & set(paper) & set(truth))
    log2diff = [abs(math.log2(max(1.0, ours[q])) - math.log2(max(1.0, paper[q]))) for q in qids]

    def err(e, t):  # paper metric: max(1, est) / max(1, true), negative estimates -> 1
        return max(1.0, e) / max(1.0, t)

    e_ours = [err(ours[q], truth[q]) for q in qids]
    e_paper = [err(paper[q], truth[q]) for q in qids]
    qo, qp = quantiles(e_ours), quantiles(e_paper)
    summary = {
        "ours": rel(ours_path),
        "paper": rel(paper_path),
        "n_queries": len(qids),
        "abs_log2_diff_vs_paper": {**quantiles(log2diff), "max": max(log2diff) if log2diff else None,
                                   "n_gt_1e-9": sum(d > 1e-9 for d in log2diff),
                                   "n_gt_0.1": sum(d > 0.1 for d in log2diff),
                                   "n_gt_1": sum(d > 1 for d in log2diff)},
        "estimation_error_ours": qo,
        "estimation_error_paper": qp,
        "n_below_true_ours": sum(ours[q] < truth[q] * (1 - 1e-9) for q in qids),
        "n_below_true_paper": sum(paper[q] < truth[q] * (1 - 1e-9) for q in qids),
        "median_error_ratio_ours_over_paper": qo["q50"] / qp["q50"] if qp["q50"] else None,
        "median_within_paper_iqr": qp["q25"] <= qo["q50"] <= qp["q75"],
    }
    if extra:
        summary.update(extra)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=1)
    d = summary["abs_log2_diff_vs_paper"]
    print(f"[run_sketches] {rel(ours_path)} vs paper: n={len(qids)} |log2 diff| median={d['q50']:.3g} "
          f"q90={d['q90']:.3g} max={d['max']:.3g}; error median ours={qo['q50']:.4g} paper={qp['q50']:.4g} "
          f"(paper IQR {qp['q25']:.4g}-{qp['q75']:.4g}); estimates below the true cardinality: "
          f"ours={summary['n_below_true_ours']} paper={summary['n_below_true_paper']}")
    print(f"[run_sketches] wrote {rel(out_json)}")
    return summary


def compare_fig1(bench: str, cols: int, res: Path, paper_dir: Path) -> None:
    tag = f"r5_c{cols}"
    ours = res / "accuracy_acyclic" / bench / f"corrbound_s_{bench}_{tag}.csv"
    paper = paper_dir / "accuracy_acyclic" / bench / f"corrbound_s_{bench}_{tag}.csv"
    truth = paper_dir / "accuracy_acyclic" / bench / f"truecardinality_{bench}.csv"
    if not ours.exists() or not paper.exists():
        print(f"[run_sketches] compare {bench} {tag}: missing {rel(ours) if not ours.exists() else rel(paper)}")
        return
    extra = {}
    gip = res / "accuracy_acyclic" / bench / f"gip_time_corrbound_s_{bench}_{tag}.json"
    pre_t = res / "precompute" / bench / f"sketch_time_{tag}.json"
    pre_s = res / "precompute" / bench / f"sketch_sizes_{tag}.json"
    pp = PAPER.get(bench, {}) if cols == DEFAULT_COLS[bench] else {}
    if gip.exists():
        g = json.load(open(gip))
        py = g.get("python_torch_path") or {}
        extra["gip_mean_ms"] = {"ours_kernel_best_of_n": g.get("mean_ms"), "n_best": g.get("n_best"),
                                "implementation": g.get("implementation"),
                                "python_torch_best_of_repeats": py.get("mean_ms"),
                                "python_torch_first_run": py.get("mean_ms_first_run", g.get("mean_ms_first_run")),
                                "paper": pp.get("gip_ms"), "loadavg": g.get("load_avg") or g.get("loadavg_before")}
    if pre_t.exists():
        t = json.load(open(pre_t))
        extra["precompute_seconds"] = {"ours": t.get("sketch_hash_sketches_generation"), "paper": pp.get("precompute_s"),
                                       "loadavg": t.get("loadavg_before")}
    if pre_s.exists():
        extra["space_mib"] = {"ours": json.load(open(pre_s)).get("sketch_size"), "paper": pp.get("space_mb")}
    compare(ours, paper, truth, res / "accuracy_acyclic" / bench / f"corrbound_s_{bench}_{tag}_vs_paper.json", extra)
    for k in ("gip_mean_ms", "precompute_seconds", "space_mib"):
        if k in extra:
            print(f"[run_sketches]   {k}: {extra[k]}")


def compare_fig3(bench: str, bins: int, res: Path, paper_dir: Path) -> None:
    d_ours, d_paper = res / "sketch_prefiltered" / bench, paper_dir / "sketch_prefiltered" / bench
    truth = paper_dir / "accuracy_acyclic" / bench / f"truecardinality_{bench}.csv"
    for m in ("corrbound_s", "ucisketch"):
        ours, paper = d_ours / f"{m}_{bench}_r5_c{bins}.csv", d_paper / f"{m}_{bench}_r5_c{bins}.csv"
        if not ours.exists() or not paper.exists():
            print(f"[run_sketches] compare prefiltered {m} {bins}: missing {rel(ours) if not ours.exists() else rel(paper)}")
            continue
        compare(ours, paper, truth, d_ours / f"{m}_{bench}_r5_c{bins}_vs_paper.json")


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
    ap.add_argument("--paper-dir", default="results/paper")
    ap.add_argument("--quick", action="store_true", help="first 10 queries only (the sketches are still built in full)")
    ap.add_argument("--seed", type=int, default=0, help="hash seed (default 0; -1 = no fixed seed)")
    ap.add_argument("--repeats", type=int, default=3, help="Python/torch GIP time (informational): best of N (default 3)")
    ap.add_argument("--kernel-n-best", type=int, default=10, help="kernel-only GIP time (Table 1): best of N (default 10)")
    ap.add_argument("--reuse-sketches", action="store_true",
                    help="do not rebuild the sketches if output/sketches holds them with the same rows/cols/seed "
                         "(the Table 2 sketch build time of an earlier run is kept)")
    ap.add_argument("--threads", type=int, default=4, help="torch/OpenMP threads for the sketch build (default 4)")
    ap.add_argument("--compare-only", action="store_true", help="do not run, only compare existing outputs with the paper")
    ap.add_argument("--allow-missing-deps", action="store_true",
                    help="exit 0 with a warning if torch/kwisehash are missing (figures then use results/paper)")
    args = ap.parse_args()

    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    res = Path(args.results_dir) if Path(args.results_dir).is_absolute() else REPO / args.results_dir
    paper_dir = Path(args.paper_dir) if Path(args.paper_dir).is_absolute() else REPO / args.paper_dir
    rc_all = 0

    if args.prefiltered:
        benches = ["stats", "joblight"] if args.benchmark == "all" else [args.benchmark or "stats"]
        for b in benches:
            if not args.compare_only:
                cmd = [sys.executable, str(EXP), "--mode", "prefiltered", "--benchmark", b, "--results-dir", str(res),
                       "--bins", *map(str, args.bins)] + (["--quick"] if args.quick else [])
                rc_all |= run(cmd)
            for n in args.bins:
                compare_fig3(b, n, res, paper_dir)
        return rc_all

    benches = ["stats", "joblight"] if args.benchmark in (None, "all") else [args.benchmark]
    if not args.compare_only and not sketch_deps_ok():
        msg = ("[run_sketches] torch/kwisehash not installed -> CorrBound-s (Fig 1, Tables 1-2) NOT run.\n"
               "  Install with scripts/setup_sketches.sh; until then figures/tables use results/paper for CorrBound-s.")
        print(msg, file=sys.stderr)
        return 0 if args.allow_missing_deps else 2
    for b in benches:
        cols = args.cols or DEFAULT_COLS[b]
        if not args.compare_only:
            cmd = [sys.executable, str(EXP), "--benchmark", b, "--rows", "5", "--cols", str(cols), "--results-dir", str(res),
                   "--seed", str(args.seed), "--repeats", str(args.repeats), "--threads", str(args.threads),
                   "--kernel-n-best", str(args.kernel_n_best)]
            cmd += ["--quick"] if args.quick else []
            cmd += ["--reuse-sketches"] if args.reuse_sketches else []
            rc = run(cmd)
            rc_all |= rc
            if rc:
                continue
        compare_fig1(b, cols, res, paper_dir)
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
