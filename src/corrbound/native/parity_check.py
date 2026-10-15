"""Parity (and per-query timing) of the native pipeline against the Python path.

For every workload query of a benchmark:
  Python  : parse_sql_query_to_join_graph (sqlparse) -> fetch_statistics_for_query (DuckDB)
            -> CompressedTensor.fetch_tensor_estimates (scipy/numpy) -> fetch_corr_norms
            -> run_solver(method='berge')
  native  : NativeEstimator.fetch (libcorrnative.so: parse + stats + GIP in one C call)
            -> NativeEstimator.estimate (same Python LP / corr norms on the native stats)
Checks: statistics dict identical (exact float equality), predicate ids identical,
DotProdStats (k>=3 exact; 2-way equal to the Python path's candidate vectors evaluated in
float64 within --tol-2way-f64, the difference to the Python float32 sdot values is reported
against --tol-2way), final estimate within --tol-est relative in log2 space, or a difference
that disappears when the Python 2-way values are substituted (float32 rounding) and is at most
--tol-est-explained relative.
Writes a JSON report + per-query CSV.
Both paths use the same tensor variant (--tensor-variant, else $CORRBOUND_TENSOR_VARIANT,
else "all"); the per-query CSV also records how many inner products each path computes.

    python -m corrbound.native.parity_check --benchmark stats
    python -m corrbound.native.parity_check --benchmark joblight --queries 1-10
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as pystats
import sys
import time
import traceback
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# The Python path only needs single-threaded BLAS (1-D sdot, scipy sparse); idle-spinning
# OpenBLAS worker threads would otherwise steal cores from the native OpenMP k-way kernels.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def _import_tensor(benchmark: str):
    """Import the Python tensor path for `benchmark` (the functions read BENCHMARK at call time)."""
    os.environ["CORRBOUND_MODE"] = "tensor"
    try:
        os.environ["BENCHMARK"] = benchmark
        import corrbound.tensor.tensor as tt  # noqa: F401
    except ValueError:
        os.environ.pop("BENCHMARK", None)
        import corrbound.tensor.tensor as tt  # noqa: F401
    os.environ["BENCHMARK"] = benchmark
    import corrbound.tensor.k_way_approx as kwa
    import corrbound.tensor.two_way_approx as twa
    return tt, kwa, twa


def _parse_range(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(1, n + 1))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [q for q in out if 1 <= q <= n]


def _rel(a: float, b: float) -> float:
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _py_two_way_f64(tensor, twa, jg, aliases, cols) -> float:
    """The Python path's 2-way value evaluated in float64: the same candidate vectors (float32 SVD
    embeddings from the 2-way pickle) and the same min over candidate pairs, but each dot product
    accumulated in float64 (as the native code does) instead of float32 BLAS sdot."""
    import numpy as np
    cache = twa.TwoWayQueryMatrixCache()
    rows = []
    for al, c in zip(aliases, cols):
        v = jg.vertices[al]
        vecs = []
        for pred in tensor._get_predicates_for_attribute(v, c):
            dv, bid, is_mcv = tensor._extract_predicate_info(pred)
            x = cache.get_cached_matrix_slice(v.relation_name.lower(), c.lower(), dv, bid, is_mcv, "X_hat")
            vecs.append(np.asarray(x, dtype=np.float64))
        rows.append(vecs)
    return min(float(np.dot(x1, x2)) for x1 in rows[0] for x2 in rows[1])


def _log2_rel(a: float, b: float) -> float:
    la, lb = math.log2(max(a, 1e-300)), math.log2(max(b, 1e-300))
    return abs(la - lb) / max(1.0, abs(lb))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=["stats", "joblight"])
    ap.add_argument("--R", default=None, help="k-way rank (default stats 15000, joblight 250000)")
    ap.add_argument("--db", default=None, help="DuckDB statistics DB for BOTH paths (default data/duckdb/<db>_duckdb.db)")
    ap.add_argument("--stat-blob", default=None)
    ap.add_argument("--tensor-blob", default=None)
    ap.add_argument("--queries", default=None, help="1-based ids, e.g. '1-20,33' (default all)")
    ap.add_argument("--reps", type=int, default=5, help="native timing: best-of-N calls per query")
    ap.add_argument("--no-corr", action="store_true", help="disable corr norms (join_corr_norms_enabled=False)")
    ap.add_argument("--tol-2way", type=float, default=1e-6,
                    help="2-way tolerance: |py-native| / max(|py|, |native|, 1)")
    ap.add_argument("--tol-est", type=float, default=1e-9)
    ap.add_argument("--tol-est-explained", type=float, default=1e-4,
                    help="cap on an estimate difference explained by the float32 2-way dots: "
                         "|py-native| / max(|py|, |native|) (default 1e-4)")
    ap.add_argument("--tol-2way-f64", type=float, default=1e-9,
                    help="2-way: native vs the Python path's candidates evaluated in float64, "
                         "|py64-native| / max(|py64|, |native|, 1) (default 1e-9)")
    ap.add_argument("--threads", type=int, default=None, help="OpenMP threads of the native k-way kernels")
    ap.add_argument("--tensor-variant", default=None, choices=["all", "most_selective"],
                    help="tensor variant of BOTH paths (default: $CORRBOUND_TENSOR_VARIANT, else 'all')")
    ap.add_argument("--out-dir", default=None, help="default results/reproduced/estimation_time_optimized/<bench>")
    ap.add_argument("--no-reference", action="store_true",
                    help="skip the Python reference check (StatIndex rebuilt from stat_index.bin)")
    a = ap.parse_args(argv)

    bench = a.benchmark
    tt, kwa, twa = _import_tensor(bench)
    from corrbound.config.paths import CorrBoundPaths
    from corrbound.config.corrbound_config import CorrBoundConfig
    from corrbound.config.benchmark_schema import load_benchmark_schema
    from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
    from corrbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
    from corrbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
    from corrbound.join_corr.sql_corr_norms_fetcher import fetch_corr_norms
    from corrbound.solver.main import run_solver
    from corrbound.native import DEFAULT_R, NativeEstimator, to_estimation_sql

    R = str(a.R or DEFAULT_R[bench])
    corr = not a.no_corr
    config = CorrBoundConfig(benchmark_name=bench, tensor_enabled=True, join_corr_norms_enabled=corr)
    schema = load_benchmark_schema(config)
    dbm = DatabaseManager(schema)
    if a.db:
        dbm.duckdb_file = str(a.db)
    if not os.path.exists(dbm.duckdb_file):
        print(f"missing DuckDB {dbm.duckdb_file}", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    kwa.load_dict_vectors(bench, R)
    twa.load_dict_vectors(bench)
    tensor = tt.CompressedTensor(schema, dbm, variant=a.tensor_variant)
    t_py_load = time.perf_counter() - t0

    t0 = time.perf_counter()
    ne = NativeEstimator(bench, R=R, stat_blob=a.stat_blob, tensor_blob=a.tensor_blob,
                         threads=a.threads, corr_norms=corr, db_path=dbm.duckdb_file,
                         variant=tensor.variant).load()
    t_native_load = time.perf_counter() - t0
    native_threads = ne._lib.nt_set_threads(0)       # 0 = query only
    if corr:
        ne._duckdb()          # open the corr-norm DuckDB connection outside the timed loop
    ref_idx = None
    if not a.no_reference:
        from corrbound.native.export_blob import load_blob
        from corrbound.native.stat_index import fetch_statistics_native_main
        ref_idx = load_blob(str(ne.stat_blob))

    queries = open(CorrBoundPaths.WORKLOADS_DIR / bench / f"{bench}Queries.sql").read().splitlines()
    queries = [q for q in queries if q.strip()]
    qids = _parse_range(a.queries, len(queries))
    con = dbm.create_or_load_db(read_only=True)

    rows, fails = [], []
    agg = {"reference_stats_equal": 0, "stats_equal": 0, "ids_equal": 0, "dots_kway_exact": 0, "dots_2way_ok": 0, "est_ok": 0,
           "max_rel_2way": 0.0, "max_rel_kway": 0.0, "max_log2rel_est": 0.0, "n_2way": 0, "n_kway": 0,
           "py_errors": 0, "native_errors": 0, "both_errors": 0, "max_rel_est": 0.0,
           "est_diff_explained_by_2way": 0, "max_rel_2way_vs_f64": 0.0, "n_2way_outside_tol_f32_within_f64": 0}
    for qi in qids:
        sql = queries[qi - 1]
        r = {"query": qi}
        # ---------------- Python path ----------------
        py_err = None
        try:
            t0 = time.perf_counter()
            jg = parse_sql_query_to_join_graph(to_estimation_sql(sql), schema)
            t1 = time.perf_counter()
            st_py = fetch_statistics_for_query(config, dbm, jg)
            t2 = time.perf_counter()
            dots_py, _, gip_s = tensor.fetch_tensor_estimates(jg, debug_timing=False)
            t3 = time.perf_counter()
            corr_py = fetch_corr_norms(con, jg, config.p_max) if corr else {}
            t4 = time.perf_counter()
            est_py, _ = run_solver(jg, st_py, dots_py, corr_py, method="berge")
            t5 = time.perf_counter()
            r.update(py_parse_us=(t1 - t0) * 1e6, py_fetch_us=(t2 - t1) * 1e6, py_gip_us=(t3 - t2) * 1e6,
                     py_gip_inner_us=gip_s * 1e6, py_corr_us=(t4 - t3) * 1e6, py_lp_us=(t5 - t4) * 1e6,
                     py_estimate=float(est_py))
        except Exception as e:  # noqa: BLE001
            py_err = f"{type(e).__name__}: {e}"
            r["py_error"] = py_err[:300]
        # ---------------- native path ----------------
        nat_err = None
        try:
            st_n, dots_n, tm = ne.fetch(sql)
            cnt = ne.last_counts()
            ids_n = list(ne.last_ids)
            dot_cols = list(ne.last_dot_cols)
            best = dict(tm)
            for _ in range(max(0, a.reps - 1)):
                t = ne.fetch_raw(sql)
                best = {k: min(best[k], t[k]) for k in best}
            est_n, tm2 = ne.estimate(sql)
            r.update(parse_us=best["parse_us"], fetch_us=best["fetch_us"], gip_us=best["gip_us"],
                     native_py_parse_us=tm2["py_parse_us"], native_corr_us=tm2["corr_us"],
                     native_lp_us=tm2["lp_us"], native_estimate=float(est_n),
                     n_stats=len(st_n), n_dots=len(dots_n), native_n_ip_2way=cnt["n_ip_2way"],
                     native_n_ip_kway=cnt["n_ip_kway"], native_n_candidates=cnt["n_candidates"])
        except Exception as e:  # noqa: BLE001
            nat_err = f"{type(e).__name__}: {e}"
            r["native_error"] = nat_err[:300]
        if py_err or nat_err:
            agg["py_errors"] += bool(py_err); agg["native_errors"] += bool(nat_err)
            agg["both_errors"] += bool(py_err and nat_err)
            if bool(py_err) != bool(nat_err):
                fails.append((qi, "error mismatch", py_err, nat_err))
            rows.append(r)
            continue
        # inner products the Python path computes: per relation subset the product of the candidate
        # counts (variant "all": equalities + inequalities + unconstrained per relation), else 1
        for kk, sel in (("py_n_ip_2way", lambda n: n == 2), ("py_n_ip_kway", lambda n: n >= 3)):
            r[kk] = sum(math.prod(len(tensor._get_predicates_for_attribute(jg.vertices[al], c))
                                  for al, c in zip(aliases, cols))
                        for (_, aliases, _), cols in zip(dots_n, dot_cols) if sel(len(aliases)))
        # ---------------- compare ----------------
        # statistics
        st_ok = set(st_py) == set(st_n) and all(
            len(st_py[k]) == len(st_n[k]) and all(
                (x is None and y is None) or (x is not None and y is not None and float(x) == y)
                for x, y in zip(st_py[k], st_n[k])) for k in st_py)
        agg["stats_equal"] += st_ok
        if ref_idx is not None:        # Python reference StatIndex (blob round trip)
            st_ref = fetch_statistics_native_main(ref_idx, config.p_max,
                                                  parse_sql_query_to_join_graph(to_estimation_sql(sql), schema))
            ref_ok = set(st_ref) == set(st_py) and all(
                [None if x is None else float(x) for x in st_ref[k]] ==
                [None if x is None else float(x) for x in st_py[k]] for k in st_py)
            agg["reference_stats_equal"] += ref_ok
            if not ref_ok:
                fails.append((qi, "reference stats"))
        if not st_ok:
            diff = [(k, st_py.get(k), st_n.get(k)) for k in sorted(set(st_py) | set(st_n))
                    if st_py.get(k) != st_n.get(k)]
            fails.append((qi, "stats", str(diff[:2])[:400]))
        # predicate ids (the Python fetch set them on jg)
        ids_py = []
        for v in jg.vertices.values():
            ids_py += [("eq", v.alias, p.col_id, p.mcv_id) for p in v.equalities]
            ids_py += [("rng", v.alias, p.col_id, p.range_id) for p in v.inequalities]
        ids_ok = sorted(ids_py, key=str) == sorted(ids_n, key=str)
        agg["ids_equal"] += ids_ok
        if not ids_ok:
            fails.append((qi, "ids", str(sorted(ids_py, key=str))[:200], str(sorted(ids_n, key=str))[:200]))
        # dot stats: multiset per (python pool id, sorted aliases)
        def group(dots, remap_cols=None):
            g = {}
            for i, (pid, aliases, est) in enumerate(dots):
                if remap_cols is not None:
                    pid = jg.join_pool_map[(aliases[0], remap_cols[i][0])]
                g.setdefault((pid, tuple(sorted(aliases))), []).append(float(est))
            return {k: sorted(v) for k, v in g.items()}
        gp, gn = group(dots_py), group(dots_n, dot_cols)
        # the Python 2-way values recomputed in float64 (same candidates, same min)
        gf = {}
        for (pid, aliases, _), cols in zip(dots_n, dot_cols):
            if len(aliases) == 2:
                key = (jg.join_pool_map[(aliases[0], cols[0])], tuple(sorted(aliases)))
                gf.setdefault(key, []).append(_py_two_way_f64(tensor, twa, jg, aliases, cols))
        gf = {k: sorted(v) for k, v in gf.items()}
        d_ok_k = d_ok_2 = True
        if set(gp) != set(gn) or any(len(gp[k]) != len(gn[k]) for k in gp):
            d_ok_k = d_ok_2 = False
            fails.append((qi, "dot keys", str(sorted(set(gp) ^ set(gn)))[:300]))
        else:
            for key in gp:
                for i_, (x, y) in enumerate(zip(gp[key], gn[key])):
                    rd = _rel(x, y)
                    if len(key[1]) == 2:
                        # relative for |value| >= 1, absolute below (float32 sdot rounding dominates
                        # for near-zero or negative SVD dots)
                        rd = abs(x - y) / max(abs(x), abs(y), 1.0)
                        agg["n_2way"] += 1
                        agg["max_rel_2way"] = max(agg["max_rel_2way"], rd)
                        # the native value must equal the float64 evaluation of the Python candidates
                        f = gf[key][i_]
                        rf = abs(f - y) / max(abs(f), abs(y), 1.0)
                        agg["max_rel_2way_vs_f64"] = max(agg["max_rel_2way_vs_f64"], rf)
                        if not rf <= a.tol_2way_f64:
                            d_ok_2 = False
                            fails.append((qi, "2way-f64", key, f, y, rf))
                        elif not rd <= a.tol_2way:
                            # outside the float32 tolerance, but identical in float64: the difference is
                            # the float32 accumulation of the Python sdot (cancellation in small values)
                            agg["n_2way_outside_tol_f32_within_f64"] += 1
                    else:
                        agg["n_kway"] += 1
                        agg["max_rel_kway"] = max(agg["max_rel_kway"], rd)
                        if not x == y:
                            d_ok_k = False
                            fails.append((qi, "kway", key, x, y, rd))
        agg["dots_kway_exact"] += d_ok_k
        agg["dots_2way_ok"] += d_ok_2
        # estimate
        lr = _log2_rel(r["native_estimate"], r["py_estimate"])
        r["log2_rel_diff"] = lr
        r["rel_diff"] = _rel(r["native_estimate"], r["py_estimate"])
        agg["max_log2rel_est"] = max(agg["max_log2rel_est"], lr)
        agg["max_rel_est"] = max(agg.get("max_rel_est", 0.0), r["rel_diff"])
        est_ok = lr <= a.tol_est
        agg["est_ok"] += est_ok
        if not est_ok:
            # Python's 2-way dots are float32 BLAS sdot results, the native ones float64
            # reductions of the same float32 embeddings. Re-solve the LP with the NATIVE
            # statistics + NATIVE k>=3 values but the PYTHON 2-way values: if that matches the
            # Python estimate, the whole difference is the 2-way float32 rounding.
            try:
                py2 = {k: list(v) for k, v in gp.items() if len(k[1]) == 2}
                mixed = []
                for i, (pid, aliases, est) in enumerate(dots_n):
                    pid = jg.join_pool_map[(aliases[0], dot_cols[i][0])]
                    if len(aliases) == 2:
                        grp = gn[(pid, tuple(sorted(aliases)))]
                        est = py2[(pid, tuple(sorted(aliases)))][grp.index(float(est))]
                    mixed.append((pid, aliases, est))
                est_mix, _ = run_solver(jg, st_n, mixed, corr_py, method="berge")
                ok2 = _log2_rel(float(est_mix), r["py_estimate"]) <= a.tol_est
            except Exception as e:  # noqa: BLE001
                ok2 = False
                r["subst_error"] = str(e)[:200]
            r["est_ok_with_py_2way"] = ok2
            ok2 = ok2 and r["rel_diff"] <= a.tol_est_explained
            agg["est_diff_explained_by_2way"] = agg.get("est_diff_explained_by_2way", 0) + ok2
            if ok2:
                agg["max_rel_est_explained"] = max(agg.get("max_rel_est_explained", 0.0), r["rel_diff"])
            fails.append((qi, "estimate", r["py_estimate"], r["native_estimate"], lr,
                          "explained by 2-way float32" if ok2 else
                          "NOT explained by 2-way" if not r["est_ok_with_py_2way"] else
                          f"2-way float32, but above --tol-est-explained {a.tol_est_explained:g}"))
        r.update(stats_equal=st_ok, ids_equal=ids_ok, dots_kway_exact=d_ok_k, dots_2way_ok=d_ok_2, est_ok=est_ok)
        rows.append(r)
        print(f"q{qi}: stats={'OK' if st_ok else 'DIFF'} ids={'OK' if ids_ok else 'DIFF'} "
              f"kway={'OK' if d_ok_k else 'DIFF'} 2way={'OK' if d_ok_2 else 'DIFF'} est={'OK' if est_ok else 'DIFF'} "
              f"| native parse/fetch/gip us {r['parse_us']:.1f}/{r['fetch_us']:.1f}/{r['gip_us']:.1f} "
              f"| py parse/fetch/gip us {r['py_parse_us']:.0f}/{r['py_fetch_us']:.0f}/{r['py_gip_us']:.0f}",
              flush=True)
    con.close()

    def summ(key):
        vals = [r[key] for r in rows if key in r]
        if not vals:
            return None
        return {"n": len(vals), "mean": pystats.fmean(vals), "median": pystats.median(vals), "max": max(vals)}

    timing_keys = ["parse_us", "fetch_us", "gip_us", "native_corr_us", "native_lp_us", "native_py_parse_us",
                   "py_parse_us", "py_fetch_us", "py_gip_us", "py_gip_inner_us", "py_corr_us", "py_lp_us"]
    ip_counts = {k: sum(r.get(k, 0) for r in rows) for k in
                 ("n_dots", "native_n_ip_2way", "native_n_ip_kway", "py_n_ip_2way", "py_n_ip_kway")}
    report = {"benchmark": bench, "R": R, "tensor_variant": tensor.variant,
              "inner_product_counts_total": ip_counts,
              "n_queries": len(qids), "corr_norms": corr, "db": dbm.duckdb_file,
              "stat_blob": str(ne.stat_blob), "tensor_blob": str(ne.tensor_blob), "native_reps": a.reps,
              "native_omp_threads": native_threads,
              "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED")},
              "tolerances": {"two_way_rel": a.tol_2way, "two_way_vs_float64_rel": a.tol_2way_f64,
                             "estimate_log2_rel": a.tol_est, "estimate_explained_rel_max": a.tol_est_explained},
              "load_seconds": {"python_pickles": t_py_load, "native_blobs": t_native_load},
              "parity": agg, "timings_us": {k: summ(k) for k in timing_keys},
              "failures": [list(map(str, f)) for f in fails[:200]]}
    out_dir = Path(a.out_dir) if a.out_dir else CorrBoundPaths.RESULTS_DIR / "reproduced" / "estimation_time_optimized" / bench
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"parity_{bench}_R{R}.json", "w") as f:
        json.dump(report, f, indent=1)
    cols = sorted({k for r in rows for k in r}, key=lambda k: (k != "query", k))
    with open(out_dir / f"parity_{bench}_R{R}_per_query.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    hard = [f for f in fails if not (f[1] == "estimate" and f[-1] == "explained by 2-way float32")]
    # 2-way acceptance: native == float64 evaluation of the Python candidates (tol-2way-f64); the
    # float32 tolerance (tol-2way) is reported as n_2way_outside_tol_f32_within_f64
    # "differences" = every value outside the tolerance; "unexplained" = the ones that are real parity failures
    print(json.dumps({"parity": agg, "n_queries": len(qids), "n_differences": len(fails),
                      "n_explained_by_2way_float32": len(fails) - len(hard), "n_unexplained": len(hard)}, indent=1))
    for f in fails[:10]:
        print("FAIL" if f in hard else "EXPLAINED (float32 2-way dots)", f)
    report["n_hard_failures"] = len(hard)
    report["n_unexplained"] = len(hard)
    with open(out_dir / f"parity_{bench}_R{R}.json", "w") as f:
        json.dump(report, f, indent=1)
    ok = (not hard)
    print(f"tensor variant {tensor.variant}; inner products over all queries: {ip_counts}")
    print(f"report: {out_dir / f'parity_{bench}_R{R}.json'}  -> {'PASS' if ok else 'FAIL'} "
          f"({agg['est_ok']}/{len(qids)} estimates within {a.tol_est:g} log2-rel; "
          f"{agg['est_diff_explained_by_2way']} differ only through the float32 2-way dots, by at most "
          f"{agg.get('max_rel_est_explained', 0.0):.2g} relative (cap {a.tol_est_explained:g}))")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(3)
