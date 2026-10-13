#!/usr/bin/env python
"""Fig 2 / Table 2 (SM column): cyclic subgraph-matching (SM) queries on DBLP.

For each of the 400 SM queries (benchmarks/workloads/subgraph_matching/dblp/*_8_*.sql)
the Berge/polymatroid LP is built from the l_p-norm statistics and solved:

  --mode corrbound_e  CorrBound-e: l_p norms + inter-relation constraints (generalized inner
                      products of degree vectors, p = 1..3) + intra-relation constraints
                      (corr norms); LP solved with OR-Tools GLOP (the paper setting).
  --mode lpbound      LpBound: l_p norms only (LPBuilder with inter/intra constraints off);
                      solved with the LpFlow C++ flow bound (the paper setting, --solver flow)
                      or, optionally, as the full polymatroid LP with GLOP (--solver glop).

Precomputation (done automatically, artifacts in output/sm/, see
corrbound.cyclic.sm_precompute): DuckDB DB data/duckdb/sm_dblp_duckdb.db, LpBound statistics
(StatsGenerator, p = 1..30, inf), CorrBound degree vectors and corr norms. It is (re)timed
whenever <results-dir>/precompute/sm/statistics_time.json is missing or --recompute-stats
is given.

Outputs (<results-dir>, default results/reproduced):
  accuracy_cyclic/<mode>_dblp.csv            query,estimate,time_s   (default solver)
  accuracy_cyclic/<mode>_<solver>_dblp.csv   same, for a non-default solver
  precompute/sm/statistics_time.json         precompute times (+ machine load)
  precompute/sm/sizes.json                   statistics sizes on disk / in memory
time_s = LP build + solve of one query (SQL parsing excluded, as in the paper's LpBound
file), best of --repeats runs.

Run from the repo root:
  .venv/bin/python scripts/run_cyclic.py --mode corrbound_e
  .venv/bin/python -m benchmarks.experiments.accuracy_cyclic --mode lpbound --quick 20
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# must be set before numpy is imported (idle OpenBLAS threads distort timings)
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("CORRBOUND_MODE", "lpbound")  # the cyclic code never builds tensors
os.environ.setdefault("BENCHMARK", "sm")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

DATASET = "dblp"
QUERY_SIZE = 8  # the paper uses the 400 queries with 8 vertices
MODES = {
    # mode: (inter-relation constraints, intra-relation constraints, default solver, solvers)
    "corrbound_e": (True, True, "glop", ("glop",)),
    "lpbound": (False, False, "flow", ("flow", "glop")),
}
PAPER = {  # Table 2 SM column [time_s, space_mb] and Fig 2 medians (est/true)
    "table2": {"lpbound": [10.74, 0.34], "corrbound": [19.73, 7.28]},
    "median_error": {"corrbound_e": 6.23, "lpbound": 65.35},
}


def workload_dir() -> Path:
    return REPO_ROOT / "benchmarks" / "workloads" / "subgraph_matching" / DATASET


def list_queries(quick: int | None = None) -> list[str]:
    names = sorted(f[:-4] for f in os.listdir(workload_dir())
                   if f.endswith(".sql") and f"_{QUERY_SIZE}_" in f)
    if quick:
        step = max(1, len(names) // quick)  # spread over dense/sparse queries
        names = names[::step][:quick]
    return names


def machine_info() -> dict:
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load = None
    return {"host": platform.node(), "cpus": os.cpu_count(), "loadavg_1_5_15": load,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def precompute(results_dir: Path, db_path: Path, force: bool, need_corrbound: bool,
               repeats: int = 3) -> dict:
    from corrbound.cyclic import sm_precompute as smp

    time_json = results_dir / "precompute" / "sm" / "statistics_time.json"
    timed = force or not time_json.exists()
    load_before = machine_info()
    if not timed:
        return smp.ensure_precompute(db_path, need_corrbound=need_corrbound, force=False)
    runs = []
    for r in range(max(1, repeats)):
        print(f"[sm] timed precompute run {r + 1}/{max(1, repeats)}", flush=True)
        pre = smp.ensure_precompute(db_path, need_corrbound=True, force=True)
        runs.append(pre["timings"])
    per_run = [{"lpbound_s": t["lpbound_statistics"]["double_constraint_s"],
                "degree_vectors_s": t["degree_vectors_s"], "corr_norms_s": t["corr_norms_s"],
                "statistics_generator_total_s": t["lpbound_statistics"]["compute_stats_total_s"],
                "db_load_s": t.get("db_load_s")} for t in runs]
    med = {k: _median([r[k] for r in per_run]) for k in per_run[0] if per_run[0][k] is not None}
    t = {"corr_norms_s": med["corr_norms_s"], "db_load_s": med.get("db_load_s")}
    lp_s = med["lpbound_s"]
    dv_s = med["degree_vectors_s"]
    write_json(time_json, {
        "dataset": DATASET,
        "aggregation": f"median over {len(runs)} runs (per-run values in runs_s)",
        "lpbound_s": lp_s,
        "corrbound_s": lp_s + dv_s,
        "corrbound_incl_corr_norms_s": lp_s + dv_s + t["corr_norms_s"],
        "components_s": {
            "lpbound_double_constraint_norms": lp_s,
            "degree_vectors_inter_relation": dv_s,
            "corr_norms_intra_relation": t["corr_norms_s"],
            "statistics_generator_total": med["statistics_generator_total_s"],
            "duckdb_load": t.get("db_load_s"),
        },
        "runs_s": per_run,
        "paper_s": {"lpbound": PAPER["table2"]["lpbound"][0], "corrbound": PAPER["table2"]["corrbound"][0]},
        "notes": ("lpbound_s = StatsGenerator.compute_double_constraint_stats (the statistics the SM "
                  "LPs use). corrbound_s = lpbound_s + degree vectors (dev.ipynb, 'Time taken to compute "
                  "degree vectors'). Shared machine: see machine_*."),
        "machine_before": load_before,
        "machine_after": machine_info(),
    })
    sizes = smp.sizes_report(pre["statistics"], pre["dict_sm"])
    f = sizes["files"]
    lp_mb = f["lpbound_stats_pkl"]["bytes"] / 1e6
    dv_mb = sizes["degree_vectors"]["csr_bytes_uint8_data"] / 1e6
    sizes_out = {
        "dataset": DATASET,
        "lpbound_mb": round(lp_mb, 4),
        "corrbound_mb": round(lp_mb + dv_mb, 4),
        "corrbound_incl_corr_norms_mb": round(lp_mb + dv_mb + f["corr_norms_json"]["bytes"] / 1e6, 4),
        "paper_mb": {"lpbound": PAPER["table2"]["lpbound"][1], "corrbound": PAPER["table2"]["corrbound"][1]},
        "notes": ("MB = 10^6 bytes. lpbound_mb = on-disk size of the StatsGenerator pickle. corrbound_mb = "
                  "lpbound_mb + in-memory size of the degree-vector CSR matrix with 1-byte values (max "
                  "degree 38; data + indices + indptr). The pickle on disk stores uint64 values (see "
                  "degree_vectors.csr_mb_as_stored)."),
        **sizes,
    }
    write_json(results_dir / "precompute" / "sm" / "sizes.json", sizes_out)
    print(f"[sm] precompute: LpBound {lp_s:.2f} s, CorrBound {lp_s + dv_s:.2f} s "
          f"(+{t['corr_norms_s']:.2f} s corr norms); sizes LpBound {lp_mb:.2f} MB, "
          f"CorrBound {lp_mb + dv_mb:.2f} MB -> {time_json.parent}")
    return pre


def estimate_query(sql: str, statistics: dict, inter: bool, intra: bool, solver: str,
                   dict_sm, corr_norms, repeats: int = 1):
    """Returns (estimate, best build+solve seconds, parse seconds)."""
    import corrbound.cyclic.LPBuilder as LPB

    best = math.inf
    parse_s = math.inf
    est = None
    for _ in range(max(1, repeats)):
        with contextlib.redirect_stdout(io.StringIO()):  # silence the LP builder's progress output
            t0 = time.perf_counter()
            b = LPB.LPBuilder(DATASET, sql, statistics=statistics,
                              inter_relation_constraints=inter, intra_relation_constraints=intra,
                              dict_sm=dict_sm, corr_norms=corr_norms)
            t1 = time.perf_counter()
            if solver == "flow":
                obj = b.build_and_solve_flow_bound()
            else:
                b.build()
                obj = b.solve()
            t2 = time.perf_counter()
        if obj is None:
            raise RuntimeError("LP has no optimal solution")
        est = 2 ** obj
        best = min(best, t2 - t1)
        parse_s = min(parse_s, t1 - t0)
    return est, best, parse_s


def compare_with_paper(out_csv: Path, mode: str, solver: str) -> None:
    import numpy as np
    import pandas as pd

    paper_dir = REPO_ROOT / "results" / "paper" / "accuracy_cyclic"
    rep = pd.read_csv(out_csv)
    true = pd.read_csv(paper_dir / f"truecardinality_{DATASET}.csv").rename(columns={"estimate": "true"})
    df = rep.merge(true, on="query")
    err = df["estimate"] / df["true"]  # Fig 2 metric (notebook): estimate / TrueCard
    print(f"[compare] {mode} ({solver}): {len(df)} queries, median error {err.median():.2f} "
          f"(paper, all 400 queries: {PAPER['median_error'].get(mode)}), "
          f"{int((err < 1).sum())} estimates below the true cardinality")
    paper_file = paper_dir / f"{mode}_{DATASET}.csv"
    if paper_file.exists():
        p = pd.read_csv(paper_file)[["query", "estimate"]].rename(columns={"estimate": "paper"})
        m = df.merge(p, on="query")
        d = np.abs(np.log2(m["estimate"]) - np.log2(m["paper"]))
        rel = np.abs(m["estimate"] / m["paper"] - 1)
        perr = m["paper"] / m["true"]
        print(f"[compare] vs results/paper/{paper_file.name}: {len(m)} common queries, "
              f"max |log2 diff| {d.max():.3g}, within 1%: {int((rel <= 0.01).sum())}/{len(m)}, "
              f"within 1e-9 rel: {int((rel <= 1e-9).sum())}/{len(m)}; paper median error on these "
              f"queries {perr.median():.2f}")


def run(args) -> Path:
    inter, intra, default_solver, solvers = MODES[args.mode]
    solver = args.solver or default_solver
    if solver not in solvers:
        raise SystemExit(f"--solver {solver} is not supported for --mode {args.mode} "
                         f"(the flow bound cannot express the inter/intra-relation constraints)")
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = REPO_ROOT / results_dir
    from corrbound.cyclic import sm_precompute as smp

    db_path = Path(args.db) if args.db else smp.DEFAULT_DB_PATH
    pre = precompute(results_dir, db_path, args.recompute_stats, need_corrbound=inter or intra,
                     repeats=args.precompute_repeats)

    queries = list_queries(args.quick)
    name = f"{args.mode}_{DATASET}.csv" if solver == default_solver else f"{args.mode}_{solver}_{DATASET}.csv"
    out_csv = results_dir / "accuracy_cyclic" / name
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    partial = out_csv.with_name(out_csv.name + ".partial")
    print(f"[run] mode={args.mode} solver={solver} queries={len(queries)} repeats={args.repeats} "
          f"load={machine_info()['loadavg_1_5_15']} -> {out_csv}", flush=True)
    t_start = time.perf_counter()
    times = []
    with open(partial, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query", "estimate", "time_s"])
        for i, q in enumerate(queries, 1):
            sql = (workload_dir() / f"{q}.sql").read_text()
            est, t, _ = estimate_query(sql, pre["statistics"], inter, intra, solver,
                                       pre["dict_sm"], pre["corr_norms"], args.repeats)
            w.writerow([q, repr(float(est)), repr(t)])
            f.flush()
            times.append(t)
            if i % 25 == 0 or i == len(queries):
                el = time.perf_counter() - t_start
                print(f"[run] {i}/{len(queries)} done, {el:.0f} s elapsed, "
                      f"eta {el / i * (len(queries) - i):.0f} s", flush=True)
    os.replace(partial, out_csv)
    wall = time.perf_counter() - t_start
    times.sort()
    print(f"[run] wrote {out_csv} ({len(queries)} queries) in {wall:.1f} s; per-query build+solve "
          f"median {times[len(times) // 2] * 1e3:.1f} ms, mean {sum(times) / len(times) * 1e3:.1f} ms; "
          f"load after {machine_info()['loadavg_1_5_15']}", flush=True)
    if not args.no_compare:
        compare_with_paper(out_csv, args.mode, solver)
    return out_csv


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Fig 2 / Table 2 (SM): CorrBound-e and LpBound on the 400 cyclic DBLP "
                    "subgraph-matching queries.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--mode", choices=sorted(MODES), required=True,
                    help="corrbound_e (inter+intra-relation constraints) or lpbound (none)")
    ap.add_argument("--solver", choices=["glop", "flow"], default=None,
                    help="LP solver: glop (OR-Tools; default for corrbound_e) or flow (LpFlow C++ "
                         "flow bound; default for lpbound, as in the paper)")
    ap.add_argument("--quick", type=int, nargs="?", const=10, default=None, metavar="N",
                    help="only N queries spread over the workload (default N=10)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="build+solve each LP this many times, report the best time (default 1)")
    ap.add_argument("--results-dir", default="results/reproduced",
                    help="output root (default results/reproduced)")
    ap.add_argument("--db", default=None,
                    help="DuckDB file for the DBLP tables (default data/duckdb/sm_dblp_duckdb.db)")
    ap.add_argument("--recompute-stats", action="store_true",
                    help="rebuild the DB and all SM statistics and re-time them")
    ap.add_argument("--precompute-repeats", type=int, default=3,
                    help="timed precompute runs; the median is reported (default 3)")
    ap.add_argument("--no-compare", action="store_true",
                    help="do not print the comparison with results/paper")
    return ap


def _require_lpflow() -> None:
    """LPBuilder imports the LpFlow extension at module level (for every mode and solver): fail before the
    SM precompute, with the build hint, instead of with a traceback after it."""
    try:
        import corrbound.LpFlow.flow_bound_wrapper  # noqa: F401
    except ImportError as e:
        sys.exit(f"[accuracy_cyclic] the LpFlow extension is not built ({e}).\n"
                 "  Build it with scripts/build_cpp.sh (./reproduce.sh does this unless --skip-setup is given).")


def main(argv=None) -> None:
    os.chdir(REPO_ROOT)  # the paper code has relative paths; keep all side effects in the repo
    args = build_parser().parse_args(argv)
    _require_lpflow()
    run(args)


if __name__ == "__main__":
    main()
