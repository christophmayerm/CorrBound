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
--out-subdir writes a run to <results-dir>/accuracy_acyclic/<bench>/<subdir>/ and compares it with
<paper-dir>/accuracy_acyclic/<bench>/<subdir>/ when that exists.

Outputs (under <results-dir>/accuracy_acyclic/<bench>/):
  corrbound_d_<bench>_R<R>.csv                 QueryID, corrbound_Estimate
  corrbound_e_<bench>.csv                      copy of R9000000
  lpbound_<bench>.csv                          QueryID, lpbound_Estimate
  gip_time_corrbound_d_<bench>_R<R>.json       {"per_query_seconds": [...], "mean_ms": x, "implementation": ...,
                                                "n_best": N, "threads": T, "load_avg": ...}  (Table 1, Fig 4)
  subqueries/corrbound_d_<bench>_R<R>_subqueries.csv, subqueries/lpbound_<bench>_subqueries.csv
                                               QueryID, SubqueryID, Tables, <m>_Estimate
  compare_with_paper.json                      reproduced vs results/paper (+ optional extra references)

GIP timing (Table 1 "a", Fig 4 labels; --gip-impl native, the default): after the estimates of a rank, every query's
generalized inner products are computed again by the native C kernels (corrbound.tensor.gip_timing: libcorrnative.so,
blobs built on demand under output/native/<bench>/), warm, best of --gip-n-best calls, --gip-threads OpenMP threads;
only the GIP computation is timed (no SQL parsing, statistics / MCV-id lookups or Python). Every native value is
checked against the Python path's DotProdStats of the same query (JSON key parity). The JSON also keeps a single-thread
pass and the Python path's own GIP time (first call per query, key python_paper_path). --gip-impl python reports the
Python time instead (also used when the native library cannot be built).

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
# Table 1 / Fig 4 paper values (ms), for the comparison report only
PAPER_GIP_MS = {("joblight", "50000"): 3.2, ("joblight", "100000"): 4.57, ("joblight", "250000"): 8.48,
                ("joblight", "500000"): 14.57, ("joblight", "750000"): 20.6, ("joblight", "1000000"): 26.2,
                ("joblight", "9000000"): 59.13, ("stats", "15000"): 3.57, ("stats", "9000000"): 5.97}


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


def gip_timing(benchmark: str, R: str, tensor_dir: Path, items, captured, args, tensor_variant: str,
               gip_first, gip_min, est_load, wall) -> dict:
    """The gip_time_*.json content: kernel-only GIP time per query (native C kernels, best of --gip-n-best, see
    corrbound.tensor.gip_timing), the native-vs-Python parity of the values, and the Python path's own GIP time."""
    from corrbound.tensor.gip_timing import (IMPLEMENTATION, TIMED_SCOPE, NativeGIPTimer, compare_dot_stats, load_avg as la,
                                             merge_parity)

    def stats(xs):
        return {"per_query_seconds": xs, "mean_ms": 1000 * float(np.mean(xs)), "median_ms": 1000 * float(np.median(xs))}

    out = {"benchmark": benchmark, "R": int(R), "tensor_variant": tensor_variant,
           "n_queries": len(items), "estimation_wall_s": round(wall, 3)}
    python = {**{k + "_first_call": v for k, v in stats(gip_first).items()},
              "per_query_seconds_min_of_repeats": gip_min, "repeats": args.gip_repeats,
              "mean_ms_min_of_repeats": 1000 * float(np.mean(gip_min)), "load_avg": est_load,
              "note": "CompressedTensor.fetch_tensor_estimates (Python/NumPy), its dot_product_estimation_time; "
                      "first call per query, during the estimation run"}
    reason = None
    if args.gip_impl == "python":
        reason = "--gip-impl python"
    if reason is None:
        try:
            timer = NativeGIPTimer(benchmark, R, tensor_dir, threads=args.gip_threads, n_best=args.gip_n_best,
                                   variant=tensor_variant, log=lambda m: print(f"[{benchmark}] {m}", flush=True))
        except Exception as e:  # noqa: BLE001  (no compiler / blob export failed: report the Python time instead)
            reason = f"native kernels unavailable: {type(e).__name__}: {e}"
            print(f"[{benchmark}] WARNING: {reason}; the GIP time is the Python path's", flush=True)
    if reason is not None:
        out.update(stats(gip_first))
        out.update({"implementation": "Python implementation (CompressedTensor.fetch_tensor_estimates), first call per query",
                    "n_best": 1, "threads": 1, "load_avg": est_load, "native_not_used": reason, "python_paper_path": python})
        return out
    try:
        parity = merge_parity([compare_dot_stats(timer.dot_stats(sql, jg), py)
                               for (_q, _s, _t, sql), (jg, py) in zip(items, captured) if jg is not None])
        parity["ok"] = parity["n_missing"] == 0 and parity["max_rel_diff_kway"] <= 1e-9 and parity["max_rel_diff_2way"] <= 1e-5
        parity["tolerance"] = "k>=3: 1e-9, 2-way: 1e-5 (float64 vs float32 accumulation), relative to max(|a|, |b|, 1)"
        la0 = la()
        per_q = [timer.time_query(sql) for (_q, _s, _t, sql) in items]
        la1 = la()
        out.update(stats(per_q))
        out.update({"implementation": IMPLEMENTATION, "timed_scope": TIMED_SCOPE, "n_best": timer.n_best,
                    "warmup": timer.warmup, "threads": timer.threads, "nproc": os.cpu_count(),
                    "load_avg": {"start": la0, "end": la1}})
        if args.gip_single_thread and timer.threads > 1:
            th = timer.threads
            timer.set_threads(1)
            single = [timer.time_query(sql) for (_q, _s, _t, sql) in items]
            timer.set_threads(th)
            out["single_thread"] = {k: v for k, v in stats(single).items()}
            out["single_thread"]["load_avg_end"] = la()
        out["parity"] = parity
        out["blobs"] = {k: os.path.relpath(v["blob"], project_root) for k, v in timer.provenance.items()
                        if isinstance(v, dict)}
    finally:
        timer.close()
    if not parity["ok"]:
        print(f"[{benchmark}] WARNING: native GIP values differ from the Python path: {parity}", flush=True)
    out["python_paper_path"] = python
    out["note"] = ("per_query_seconds = kernel-only GIP time per query (best of n_best warm calls of the native C "
                   "kernels, OpenMP threads = threads); python_paper_path = the Python implementation's time")
    return out


def write_estimates(path: Path, items, estimates, col: str, subqueries: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    if subqueries:
        df = pd.DataFrame({"QueryID": [i[0] for i in items], "SubqueryID": [i[1] for i in items],
                           "Tables": [i[2] for i in items], col: estimates})
    else:
        df = pd.DataFrame({"QueryID": [i[0] for i in items], col: estimates})
    df.to_csv(path, index=False)


# ----------------------------------------------------------------------------------------------
# comparison with the shipped paper results
# ----------------------------------------------------------------------------------------------
def compare_csv(repro: Path, ref: Path, subqueries: bool) -> dict:
    a, b = pd.read_csv(repro), pd.read_csv(ref)
    keys = ["QueryID", "SubqueryID"] if subqueries else ["QueryID"]
    if subqueries and "SubqueryID" not in b.columns:  # paper-era format: QueryID = "<q>_<s>"
        qs = b["QueryID"].astype(str).str.split("_", expand=True)
        b["QueryID"], b["SubqueryID"] = qs[0].astype(int), qs[1].astype(int)
    ea = [c for c in a.columns if c.endswith("_Estimate")][0]
    eb = [c for c in b.columns if c.endswith("_Estimate")][0]
    m = a[keys + [ea]].merge(b[keys + [eb]], on=keys, suffixes=("_repro", "_paper"))
    x = np.maximum(m[ea + "_repro" if ea == eb else ea].astype(float), 1.0)
    y = np.maximum(m[eb + "_paper" if ea == eb else eb].astype(float), 1.0)
    d = np.abs(np.log2(x) - np.log2(y))
    rel = np.abs(x / y - 1.0)
    order = np.argsort(-d.values)[:5]
    worst = [{"key": "_".join(str(int(m.iloc[i][k])) for k in keys), "repro": float(x.iloc[i]), "paper": float(y.iloc[i]),
              "abs_log2_diff": round(float(d.iloc[i]), 6)} for i in order if d.iloc[i] > 0]
    return {"reference": str(ref.relative_to(project_root)) if ref.is_relative_to(project_root) else str(ref),
            "n_compared": int(len(m)), "n_repro": int(len(a)), "n_reference": int(len(b)),
            "max_abs_log2_diff": float(d.max()) if len(d) else None,
            "n_rel_diff_gt_1pct": int((rel > 0.01).sum()), "n_rel_diff_gt_1e-6": int((rel > 1e-6).sum()),
            "n_repro_below_reference_gt_1pct": int((x < y * 0.99).sum()), "worst": worst}


def update_compare(bench_dir: Path, key: str, entry: dict):
    p = bench_dir / "compare_with_paper.json"
    try:
        d = json.loads(p.read_text())
    except Exception:
        d = {}
    d.setdefault("note", "estimates compared after max(1, .); rel diff = |repro/paper - 1|; "
                         "timings measured on a shared, loaded machine (see load_avg)")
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
    ap.add_argument("--paper-dir", default="results/paper", help="shipped paper results for compare_with_paper.json")
    ap.add_argument("--tensor-dir", default=str(CorrBoundPaths.OUTPUT_DIR / "tensor_objs"))
    ap.add_argument("--gip-repeats", type=int, default=1,
                    help="Python path: GIP-only re-runs per query (informational python_paper_path entry of the GIP JSON: "
                         "first call and min over repeats; default 1)")
    ap.add_argument("--gip-impl", choices=["native", "python"], default="native",
                    help="implementation timed for gip_time_*.json (default native: C kernels, kernel-only; python: the "
                         "Python path's first-call time)")
    ap.add_argument("--gip-threads", type=int, default=8, help="OpenMP threads of the native GIP kernels (default 8)")
    ap.add_argument("--gip-n-best", type=int, default=10, help="native GIP timing: best of N warm calls per query (default 10)")
    ap.add_argument("--no-gip-single-thread", dest="gip_single_thread", action="store_false",
                    help="skip the additional single-thread native timing pass")
    ap.add_argument("--compare-extra", nargs="*", default=[], metavar="NAME=CSV",
                    help="extra reference CSVs for compare_with_paper.json")
    ap.add_argument("--tensor-variant", choices=["all", "most_selective"], default=None,
                    help="predicate selection of the tensor GIPs (default: env CORRBOUND_TENSOR_VARIANT, else 'all')")
    ap.add_argument("--out-subdir", default="", help="write to <results-dir>/accuracy_acyclic/<bench>/<subdir>/")
    ap.add_argument("--no-compare", action="store_true")
    ap.add_argument("--verbose", action="store_true", help="keep the library's prints")
    args = ap.parse_args()
    if args.tensor_variant:
        os.environ["CORRBOUND_TENSOR_VARIANT"] = args.tensor_variant
    from corrbound.tensor.tensor import get_tensor_variant
    tensor_variant = get_tensor_variant()

    results_root = Path(args.results_dir).resolve() / "accuracy_acyclic"
    paper_root = Path(args.paper_dir).resolve() / "accuracy_acyclic"
    tensor_dir = Path(args.tensor_dir).resolve()
    extra = dict(e.split("=", 1) for e in args.compare_extra)

    for benchmark in args.benchmark:
        os.environ["BENCHMARK"] = benchmark
        bench_dir = results_root / benchmark / args.out_subdir if args.out_subdir else results_root / benchmark
        ref_dir = paper_root / benchmark
        if args.out_subdir and (paper_root / benchmark / args.out_subdir).is_dir():
            ref_dir = paper_root / benchmark / args.out_subdir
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
                                gip_threads=gip["threads"], gip_n_best=gip["n_best"],
                                gip_python_mean_ms_first_call=round(1000 * float(np.mean(gip_first)), 4))
                if "parity" in gip:
                    run_info["gip_native_vs_python_ok"] = gip["parity"]["ok"]
                if R == EXACT_R:
                    shutil.copyfile(out, bench_dir / f"corrbound_e_{benchmark}.csv")

            if args.no_compare:
                continue
            entry = {"run": run_info}
            ref = ref_dir / f"{sub}{name}.csv"
            if ref.exists():
                entry["vs_paper"] = compare_csv(out, ref, args.subqueries)
            if not lp and not args.subqueries:
                pg = paper_root / benchmark / f"gip_time_{name}.json"
                if pg.exists():
                    entry["gip_paper_file_mean_ms"] = json.loads(pg.read_text()).get("mean_ms")
                if (benchmark, R) in PAPER_GIP_MS:
                    entry["gip_paper_reported_ms"] = PAPER_GIP_MS[(benchmark, R)]
            for ename, epath in extra.items():
                if Path(epath).exists() and (ename.startswith(name + ":") or ":" not in ename):
                    entry[f"vs_{ename.split(':', 1)[-1]}"] = compare_csv(out, Path(epath), args.subqueries)
            if args.quick:
                entry["note"] = "--quick run (first 5 queries)"
            update_compare(bench_dir, name, entry)
            vp = entry.get("vs_paper", {})
            print(f"[{benchmark}] {name}: vs paper max|log2 diff| {vp.get('max_abs_log2_diff')}, "
                  f">1%: {vp.get('n_rel_diff_gt_1pct')}/{vp.get('n_compared')}"
                  + (f", GIP mean {run_info['gip_mean_ms']} ms ({run_info['gip_implementation'].split(',')[0]}, "
                     f"{run_info['gip_threads']} threads, best of {run_info['gip_n_best']}; Python path, first call: "
                     f"{run_info['gip_python_mean_ms_first_call']} ms)" if 'gip_mean_ms' in run_info else ""), flush=True)


if __name__ == "__main__":
    main()
