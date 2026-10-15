# pyright: reportMissingTypeStubs=false
"""Acyclic accuracy experiment, Python path (Fig 1, Fig 4, Table 1 GIP part, Postgres subquery estimates).

Estimates the JOBlight (70) / STATS (146) queries -- or their connected subqueries -- with
  * CorrBound-d/-e : CORRBOUND_MODE=tensor, tensor_enabled=True, join_corr_norms_enabled=True
                     (k-way pickle of rank R + 2-way SVD pickle; R=9000000 == CorrBound-e),
  * LpBound        : tensor and corr norms off (--lpbound),
using the Python pipeline (sqlparse -> DuckDB statistics -> scipy/numpy GIP -> GLOP LP).
JOBlight has no intra-relation corr norms (every relation has one join variable).

Tensor variant (--tensor-variant, default: env CORRBOUND_TENSOR_VARIANT, else 'all'): which predicate-
conditioned degree vectors enter each generalized inner product (corrbound.tensor.tensor):
  all             every predicate of a relation and the unconstrained vector are candidates; the GIP is
                  the min over all combinations (the paper's configuration, used by the whole workflow)
  most_selective  only the most selective predicate per join column
--out-subdir writes a run to <results-dir>/accuracy_acyclic/<bench>/<subdir>/.

Outputs (under <results-dir>/accuracy_acyclic/<bench>/):
  corrbound_d_<bench>_R<R>.csv                 QueryID, corrbound_Estimate
  corrbound_e_<bench>.csv                      copy of R9000000
  lpbound_<bench>.csv                          QueryID, lpbound_Estimate
  gip_time_corrbound_d_<bench>_R<R>.json       {"per_query_seconds": [...], "mean_ms": x, "implementation": ...,
                                                "python_all_variant": {...}, "native_kernel": {...}}  (Table 1, Fig 4)
  subqueries/corrbound_d_<bench>_R<R>_subqueries.csv, subqueries/lpbound_<bench>_subqueries.csv
                                               QueryID, SubqueryID, Tables, <m>_Estimate
  run_info.json                                per run: wall time, pickle load time, number of queries, load
                                               averages, tensor variant, GIP means

GIP timing (Table 1 "a", Fig 4 labels), the paper's method: after the estimates of a rank, every query's generalized
inner products are computed once more by the Python implementation with the most_selective tensor variant (the
paper's timing runs used it); per query, the sum of the timers around its GIPs (row fetch, dense conversion, products;
no SQL parsing, statistics / predicate-id lookups or LP); the mean over the queries is the table value. The JSON also
keeps the Python time in the variant of the estimates (python_all_variant) and, with --gip-impl native, the
kernel-only time of the native C kernels (native_kernel: corrbound.tensor.gip_timing, libcorrnative.so, blobs built
on demand under output/native/<bench>/, best of --gip-n-best warm calls, --gip-threads OpenMP threads, a single-thread
pass, and the parity of every native value with the Python DotProdStats of the same query).

Needs the pickles of scripts/build_tensors.py in output/tensor_objs (or --tensor-dir) and the
statistics tables in data/duckdb/<bench>_duckdb.db (scripts/setup_data.sh / scripts/build_statistics.py).

Examples (repo root):
  .venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark stats --R 15000
  .venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark joblight --lpbound
  .venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark stats --R 15000 --subqueries
  .venv/bin/python -m benchmarks.experiments.accuracy_acyclic_tensor --benchmark stats joblight --R d e --lpbound
  .venv/bin/python benchmarks/experiments/accuracy_acyclic_tensor.py --benchmark stats --quick --results-dir /tmp/x
"""

import argparse
import contextlib
import io
import json
import os
import pickle
import shutil
import sys
import time
from pathlib import Path

# Setup corrbound package imports / working directory (run from anywhere)
project_root = Path(__file__).resolve().parent.parent.parent
src_path = project_root / "src"
for p in (str(src_path), str(project_root)):
    if p not in sys.path:
        sys.path.insert(0, p)
os.chdir(project_root)
# single-threaded BLAS: the GIP dot products are small; idle BLAS threads only add noise on shared hosts
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CORRBOUND_MODE", "tensor")

import numpy as np
import pandas as pd
from tqdm import tqdm

from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.config.paths import CorrBoundPaths

DEFAULT_RS = {
    "joblight": ["50000", "100000", "250000", "500000", "750000", "1000000", "9000000"],
    "stats": ["5000", "10000", "15000", "20000", "25000", "30000", "9000000"],
}
CORRBOUND_D_R = {"joblight": "250000", "stats": "15000"}
EXACT_R = "9000000"


def load_avg():
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def paper_config(benchmark: str, lpbound: bool = False, result_dir: str = "accuracy_acyclic") -> CorrBoundConfig:
    """The configuration of the paper runs (the __main__ block of the original script)."""
    if lpbound:
        return CorrBoundConfig(benchmark_name=benchmark, tensor_enabled=False, join_corr_norms_enabled=False,
                               dot_product_enabled=False, sketch_stats_enabled=False, result_dir=result_dir)
    return CorrBoundConfig(
        benchmark_name=benchmark,
        sketch_stats_enabled=False,
        dot_product_enabled=False,
        tensor_enabled=True,
        result_dir=result_dir,
        join_corr_norms_enabled=True,
    )


def load_tensors(benchmark: str, R: str, tensor_dir: Path):
    """Load the k-way (rank R) and 2-way pickles into the modules' globals (what load_dict_vectors does)."""
    import corrbound.tensor.k_way_approx as kw
    import corrbound.tensor.two_way_approx as tw

    with open(tensor_dir / f"dict_vectors_k_way_join_{benchmark}_{R}.pkl", "rb") as f:
        kw.dict_vectors = pickle.load(f)
    if getattr(tw, "_loaded_from", None) != (benchmark, str(tensor_dir)):
        with open(tensor_dir / f"dict_vectors_two_way_join_{benchmark}.pkl", "rb") as f:
            tw.dict_vectors_two_way = pickle.load(f)
        tw._loaded_from = (benchmark, str(tensor_dir))


def read_workload(benchmark: str, subqueries: bool, quick: bool):
    """[(QueryID, SubqueryID|None, Tables|None, SQL)]"""
    wl = CorrBoundPaths.WORKLOADS_DIR / benchmark
    if subqueries:
        df = pd.read_csv(wl / f"{benchmark}_subqueries.csv", sep="|")
        df["SubqueryID"] = df.groupby("QueryID").cumcount() + 1
        if quick:
            df = df[df["QueryID"].isin(sorted(df["QueryID"].unique())[:5])]
        return [(int(r.QueryID), int(r.SubqueryID), r.Tables, r.SQL) for r in df.itertuples()]
    with open(wl / f"{benchmark}Queries.sql") as f:
        queries = [q for q in f.read().splitlines() if q.strip()]
    items = [(i + 1, None, None, q) for i, q in enumerate(queries)]
    return items[:5] if quick else items


def _join_graph(corrbound, input_query_sql: str):
    """The SQL preprocessing + parse done at the start of CorrBound.estimate (for GIP-only repeats)."""
    from corrbound.acyclic.corrbound import _add_count_to_distinct
    from corrbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph

    q = input_query_sql
    if "*" in q and "COUNT(*)" not in q and "count(*)" not in q:
        q = q.replace("*", "COUNT(*)")
    if "DISTINCT" in q:
        q = _add_count_to_distinct(q)
    return parse_sql_query_to_join_graph(q, corrbound.benchmark_schema)


def run_workload(config: CorrBoundConfig, items, gip_repeats: int = 1, show_progress: bool = True, verbose: bool = False,
                 captured: list | None = None):
    """Estimate every item. Returns (estimates, gip_first_s, gip_min_s, wall_s_total). With `captured` (a list), the
    join graph and the Python DotProdStats of the first estimate() call of every item are appended to it."""
    from corrbound.acyclic.corrbound import CorrBound

    corrbound = CorrBound(config)
    slot: list = []
    if captured is not None and config.tensor_enabled:
        _orig = corrbound.tensor.fetch_tensor_estimates

        def _record(join_graph, debug_timing=True):
            res = _orig(join_graph, debug_timing=debug_timing)
            slot.append((join_graph, res[0]))
            return res

        corrbound.tensor.fetch_tensor_estimates = _record
    estimates, gip_first, gip_min = [], [], []
    t0 = time.time()
    for qid, sqid, _tables, sql in tqdm(items, disable=not show_progress, mininterval=5):
        label = qid if sqid is None else f"{qid}_{sqid}"
        sink = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        slot.clear()
        with sink:  # the tensor/LP code prints timing breakdowns and dual values; silence them
            est, _errs, gip_s = corrbound.estimate(input_query_sql=sql, query_id=label, verbose=False)
            if captured is not None:
                captured.append(slot[0] if slot else (None, None))
            best = gip_s
            if config.tensor_enabled and gip_repeats > 1:
                for _ in range(gip_repeats - 1):
                    jg = _join_graph(corrbound, sql)
                    _stats, _e, t = corrbound.tensor.fetch_tensor_estimates(jg, debug_timing=False)
                    best = min(best, t)
        estimates.append(est)
        gip_first.append(gip_s)
        gip_min.append(best)
    return estimates, gip_first, gip_min, time.time() - t0


PAPER_GIP_VARIANT = "most_selective"  # the tensor variant of the paper's GIP timing runs (Table 1, Fig 4)


def paper_gip_pass(benchmark: str, items) -> tuple[list[float], dict]:
    """The paper's GIP timing (Table 1, Fig 4): the Python implementation (CompressedTensor.fetch_tensor_estimates) with the
    most_selective tensor variant, one call per query; per query the sum of its per-GIP timers (seconds)."""
    from corrbound.acyclic.corrbound import CorrBound

    cb = CorrBound(paper_config(benchmark, lpbound=False))
    cb.tensor.variant = PAPER_GIP_VARIANT
    la0 = load_avg()
    per_q = []
    for _q, _s, _t, sql in items:
        jg = _join_graph(cb, sql)
        with contextlib.redirect_stdout(io.StringIO()):
            _stats, _e, t = cb.tensor.fetch_tensor_estimates(jg, debug_timing=False)
        per_q.append(t)
    return per_q, {"start": la0, "end": load_avg()}


def gip_timing(benchmark: str, R: str, tensor_dir: Path, items, captured, args, tensor_variant: str,
               gip_first, gip_min, est_load, wall) -> dict:
    """The gip_time_*.json content. Top level: the paper's method (paper_gip_pass), used by Table 1 and Fig 4.
    python_all_variant: the Python path's GIP time in the estimation run (tensor variant of the estimates).
    native_kernel: the kernel-only time of the native C kernels (best of --gip-n-best) and their parity with the
    Python values (optimized path, docs/OPTIMIZED_PIPELINE.md; only with --gip-impl native)."""
    from corrbound.tensor.gip_timing import (IMPLEMENTATION, TIMED_SCOPE, NativeGIPTimer, compare_dot_stats, load_avg as la,
                                             merge_parity)

    def stats(xs):
        return {"per_query_seconds": xs, "mean_ms": 1000 * float(np.mean(xs)), "median_ms": 1000 * float(np.median(xs))}

    paper_q, paper_load = paper_gip_pass(benchmark, items)
    out = {"benchmark": benchmark, "R": int(R), "tensor_variant": tensor_variant,
           "n_queries": len(items), "estimation_wall_s": round(wall, 3)}
    out.update(stats(paper_q))
    out.update({"implementation": f"Python implementation (CompressedTensor.fetch_tensor_estimates), tensor variant "
                                  f"{PAPER_GIP_VARIANT}, one call per query (the paper's method)",
                "timed_scope": "per query, the sum of the timers around every generalized inner product of the query: "
                               "degree-vector row fetch and conversion to dense, products and sums (k-way), SVD dots "
                               "(2-way); excludes SQL parsing, statistics and predicate-id lookups and the LP",
                "tensor_variant_timed": PAPER_GIP_VARIANT, "n_best": 1, "threads": 1, "load_avg": paper_load})
    out["python_all_variant"] = {**{k + "_first_call": v for k, v in stats(gip_first).items()},
                                 "per_query_seconds_min_of_repeats": gip_min, "repeats": args.gip_repeats,
                                 "mean_ms_min_of_repeats": 1000 * float(np.mean(gip_min)), "load_avg": est_load,
                                 "note": f"the same Python timers with tensor variant {tensor_variant} (the variant of "
                                         "the estimates); first call per query, during the estimation run"}
    if args.gip_impl == "python":
        return out
    try:
        timer = NativeGIPTimer(benchmark, R, tensor_dir, threads=args.gip_threads, n_best=args.gip_n_best,
                               variant=tensor_variant, log=lambda m: print(f"[{benchmark}] {m}", flush=True))
    except Exception as e:  # noqa: BLE001  (no compiler / blob export failed)
        print(f"[{benchmark}] WARNING: native kernels unavailable ({type(e).__name__}: {e}); no native GIP time", flush=True)
        out["native_kernel"] = {"not_used": f"{type(e).__name__}: {e}"}
        return out
    nat = {}
    try:
        parity = merge_parity([compare_dot_stats(timer.dot_stats(sql, jg), py)
                               for (_q, _s, _t, sql), (jg, py) in zip(items, captured) if jg is not None])
        parity["ok"] = parity["n_missing"] == 0 and parity["max_rel_diff_kway"] <= 1e-9 and parity["max_rel_diff_2way"] <= 1e-5
        parity["tolerance"] = "k>=3: 1e-9, 2-way: 1e-5 (float64 vs float32 accumulation), relative to max(|a|, |b|, 1)"
        la0 = la()
        per_q = [timer.time_query(sql) for (_q, _s, _t, sql) in items]
        la1 = la()
        nat.update(stats(per_q))
        nat.update({"implementation": IMPLEMENTATION, "timed_scope": TIMED_SCOPE, "tensor_variant": tensor_variant,
                    "n_best": timer.n_best, "warmup": timer.warmup, "threads": timer.threads, "nproc": os.cpu_count(),
                    "load_avg": {"start": la0, "end": la1}})
        if args.gip_single_thread and timer.threads > 1:
            th = timer.threads
            timer.set_threads(1)
            single = [timer.time_query(sql) for (_q, _s, _t, sql) in items]
            timer.set_threads(th)
            nat["single_thread"] = {k: v for k, v in stats(single).items()}
            nat["single_thread"]["load_avg_end"] = la()
        nat["parity"] = parity
        nat["blobs"] = {k: os.path.relpath(v["blob"], project_root) for k, v in timer.provenance.items()
                        if isinstance(v, dict)}
    finally:
        timer.close()
    if not parity["ok"]:
        print(f"[{benchmark}] WARNING: native GIP values differ from the Python path: {parity}", flush=True)
    out["native_kernel"] = nat
    return out


def write_estimates(path: Path, items, estimates, col: str, subqueries: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    if subqueries:
        df = pd.DataFrame({"QueryID": [i[0] for i in items], "SubqueryID": [i[1] for i in items],
                           "Tables": [i[2] for i in items], col: estimates})
    else:
        df = pd.DataFrame({"QueryID": [i[0] for i in items], col: estimates})
    df.to_csv(path, index=False)


def update_run_info(bench_dir: Path, key: str, entry: dict):
    p = bench_dir / "run_info.json"
    try:
        d = json.loads(p.read_text())
    except Exception:
        d = {}
    d.setdefault("note", "timings measured on a shared, loaded machine (see load_avg)")
    d[key] = entry
    p.write_text(json.dumps(d, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", nargs="+", choices=["stats", "joblight"], default=["stats", "joblight"])
    ap.add_argument("--R", nargs="+", help="tensor ranks; 'd' = CorrBound-d rank (JOBlight 250000, STATS 15000), "
                    "'e' = 9000000 (CorrBound-e), 'all' = the 7 ranks of Fig 4 (default unless only --lpbound is given)")
    ap.add_argument("--lpbound", action="store_true", help="also run LpBound (tensor + corr norms off)")
    ap.add_argument("--subqueries", action="store_true", help="estimate <bench>_subqueries.csv instead of the full queries")
    ap.add_argument("--quick", action="store_true", help="only the first 5 queries (for --subqueries: of the first 5 queries)")
    ap.add_argument("--results-dir", default="results/reproduced")
    ap.add_argument("--tensor-dir", default=str(CorrBoundPaths.OUTPUT_DIR / "tensor_objs"))
    ap.add_argument("--gip-repeats", type=int, default=1,
                    help="Python path: GIP-only re-runs per query (informational python_paper_path entry of the GIP JSON: "
                         "first call and min over repeats; default 1)")
    ap.add_argument("--gip-impl", choices=["native", "python"], default="python",
                    help="native: also time the native C kernels (native_kernel entry of gip_time_*.json); "
                         "the table value is the paper's Python method either way")
    ap.add_argument("--gip-threads", type=int, default=8, help="OpenMP threads of the native GIP kernels (default 8)")
    ap.add_argument("--gip-n-best", type=int, default=10, help="native GIP timing: best of N warm calls per query (default 10)")
    ap.add_argument("--no-gip-single-thread", dest="gip_single_thread", action="store_false",
                    help="skip the additional single-thread native timing pass")
    ap.add_argument("--tensor-variant", choices=["all", "most_selective"], default=None,
                    help="predicate selection of the tensor GIPs (default: env CORRBOUND_TENSOR_VARIANT, else 'all')")
    ap.add_argument("--out-subdir", default="", help="write to <results-dir>/accuracy_acyclic/<bench>/<subdir>/")
    ap.add_argument("--verbose", action="store_true", help="keep the library's prints")
    args = ap.parse_args()
    if args.tensor_variant:
        os.environ["CORRBOUND_TENSOR_VARIANT"] = args.tensor_variant
    from corrbound.tensor.tensor import get_tensor_variant
    tensor_variant = get_tensor_variant()

    results_root = Path(args.results_dir).resolve() / "accuracy_acyclic"
    tensor_dir = Path(args.tensor_dir).resolve()

    for benchmark in args.benchmark:
        os.environ["BENCHMARK"] = benchmark
        bench_dir = results_root / benchmark / args.out_subdir if args.out_subdir else results_root / benchmark
        runs = []
        if args.R or not args.lpbound:
            alias = {"d": CORRBOUND_D_R[benchmark], "e": EXACT_R, "all": None}
            rs = []
            for R in (args.R or ["all"]):
                rs += DEFAULT_RS[benchmark] if alias.get(R, R) is None else [alias.get(R, R)]
            runs += [("corrbound", str(R)) for R in dict.fromkeys(rs)]
        if args.lpbound:
            runs.append(("lpbound", None))
        items = read_workload(benchmark, args.subqueries, args.quick)
        sub = "subqueries/" if args.subqueries else ""
        sfx = "_subqueries" if args.subqueries else ""

        for kind, R in runs:
            lp = kind == "lpbound"
            os.environ["CORRBOUND_MODE"] = "lpbound" if lp else "tensor"
            config = paper_config(benchmark, lpbound=lp)
            name = f"lpbound_{benchmark}{sfx}" if lp else f"corrbound_d_{benchmark}_R{R}{sfx}"
            t_load = 0.0
            if not lp:
                t0 = time.time()
                load_tensors(benchmark, R, tensor_dir)
                t_load = time.time() - t0
            la0 = load_avg()
            print(f"[{benchmark}] {name}: {len(items)} {'subqueries' if args.subqueries else 'queries'} "
                  f"(pickle load {t_load:.1f} s, load avg {la0}"
                  + ("" if lp else f", tensor variant {tensor_variant}") + ")", flush=True)
            captured = [] if (not lp and not args.subqueries) else None
            estimates, gip_first, gip_min, wall = run_workload(
                config, items, gip_repeats=1 if args.subqueries else args.gip_repeats, verbose=args.verbose,
                captured=captured)
            la1 = load_avg()
            col = "lpbound_Estimate" if lp else "corrbound_Estimate"
            out = bench_dir / f"{sub}{name}.csv"
            write_estimates(out, items, estimates, col, args.subqueries)
            print(f"[{benchmark}] {name}: {wall:.1f} s wall -> {out.relative_to(project_root) if out.is_relative_to(project_root) else out}", flush=True)

            run_info = {"wall_s": round(wall, 3), "pickle_load_s": round(t_load, 3), "n": len(items),
                        "quick": args.quick, "load_avg_start": la0, "load_avg_end": la1}
            if not lp:
                run_info["tensor_variant"] = tensor_variant
            if not lp and not args.subqueries:
                gip = gip_timing(benchmark, R, tensor_dir, items, captured, args, tensor_variant,
                                 gip_first, gip_min, {"start": la0, "end": la1}, wall)
                (bench_dir / f"gip_time_corrbound_d_{benchmark}_R{R}.json").write_text(json.dumps(gip, indent=1) + "\n")
                run_info.update(gip_mean_ms=round(gip["mean_ms"], 4), gip_implementation=gip["implementation"],
                                gip_python_all_variant_mean_ms=round(1000 * float(np.mean(gip_first)), 4))
                if "mean_ms" in gip.get("native_kernel", {}):
                    run_info["gip_native_kernel_mean_ms"] = round(gip["native_kernel"]["mean_ms"], 4)
                    run_info["gip_native_vs_python_ok"] = gip["native_kernel"]["parity"]["ok"]
                if R == EXACT_R:
                    shutil.copyfile(out, bench_dir / f"corrbound_e_{benchmark}.csv")

            if args.quick:
                run_info["note"] = "--quick run (first 5 queries)"
            update_run_info(bench_dir, name, run_info)
            if "gip_mean_ms" in run_info:
                print(f"[{benchmark}] {name}: {len(items)} queries, GIP mean {run_info['gip_mean_ms']} ms (paper's method: "
                      f"Python, {PAPER_GIP_VARIANT}; tensor variant {tensor_variant}: "
                      f"{run_info['gip_python_all_variant_mean_ms']} ms; native kernel: "
                      f"{run_info.get('gip_native_kernel_mean_ms')} ms)", flush=True)


if __name__ == "__main__":
    main()
