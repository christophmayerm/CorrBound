#!/usr/bin/env python3
"""Export the Python-path Berge LPs of every subquery of a benchmark to the JSON format of
the C++ timing runner (docs/LP_JSON_FORMAT.md), for Table 1's LP build+solve column.

For every row of benchmarks/workloads/<B>/<B>_subqueries.csv the script runs the Python path
(CorrBound.estimate: sqlparse -> DuckDB statistics -> [tensor GIP] -> [corr norms] -> OR-Tools
GLOP Berge LP) and dumps the LP that GLOP solved, by walking the OR-Tools model
(corrbound.solver.lp_export). The runner layout is

  output/lp_json/<B>/<variant>[_R<R>]/<B>/lattice_points_<q>.txt           (L_q = #subqueries of q)
  output/lp_json/<B>/<variant>[_R<R>]/<B>/<kind>_<q>_subq_<l>.json         (l = 0..L_q-1, CSV order)
  output/lp_json/<B>/<variant>[_R<R>]/<B>/subqueries_<q>.json              (l -> tables, Python log2)
  output/lp_json/<B>/<variant>[_R<R>]/<B>_full/<kind>_<q>.json             (full queries, --full-queries mode)
  output/lp_json/<B>/<variant>[_R<R>]/python_estimates.csv                 (per subquery, Python/GLOP)
  output/lp_json/<B>/<variant>[_R<R>]/python_estimates_full.csv            (per full query)
  output/lp_json/<B>/<variant>[_R<R>]/export_report.json                   (counts, parity checks, timing)

Variants (statistics as in the paper):
  lpbound      lp-norm statistics only (no tensor, no corr norms)
  corrbound_d  + tensor GIPs from dict_vectors_k_way_join_<B>_<R>.pkl (R: stats 15000, joblight 250000)
               + two-way SVD pickle + join corr norms (JOBlight has no corr-norm rows)
  corrbound_e  same with R = 9000000 (exact degree vectors)
               (-d/-e: --tensor-variant all (default; the estimates of Fig 1) or most_selective (the paper's Table 1
               timing runs, exported to <variant>_R<R>_most_selective); recorded in export_report.json)
  corrbound_s  + 2-way and 3-way sketch inner products from output/sketches/ (5x4096 JOBlight, 5x512 STATS,
               built by scripts/run_sketches.py; the seed is recorded in <B>_sketch_meta.json), no join corr
               norms (as in the paper's sketch runs). Its LPs differ from CorrBound-d's: no corr-norm rows and
               only 2-/3-way inner-product rows. Needs the sketch dependencies (scripts/setup_sketches.sh).

Parity checks (written to export_report.json, failing checks make the exit status 1):
  * every exported LP is re-solved with OR-Tools GLOP (the Python solver) from the JSON: must equal the
    Python optimum (|delta log2| <= 1e-9 * max(1, |log2|)), i.e. the JSON holds the same LP;
  * ... and with the scipy/HiGHS reference of docs/LP_JSON_FORMAT.md section 3 (the runner's solver):
    equal within 1e-9, or within 1e-6 when the two solvers stop at points that are feasible only up to
    their ~1e-7 feasibility tolerances ('glop_tolerance': GLOP's own solution violates an exported row);
  * the full-query LP optimum equals that of the subquery covering all relations;
  * (informational, corrbound_s) the Python full-query estimates vs the reproduced accuracy CSV.

Re-runnable: an existing complete export with the same settings is skipped (use --force).
Run from the repo root:  .venv/bin/python scripts/export_lps.py --benchmark stats --variant corrbound_d
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_R = {
    "corrbound_d": {"joblight": "250000", "stats": "15000"},
    "corrbound_e": {"joblight": "9000000", "stats": "9000000"},
}
SKETCH_COLS = {"joblight": 4096, "stats": 512}   # CorrBound-s sketch width of Fig 1 / Table 1 (5 rows)
TOL_LOG2 = 1e-9     # "exact": |delta log2| <= 1e-9 * max(1, |log2|)
SOLVER_TOL = 1e-6   # scipy/HiGHS vs GLOP differences up to this are LP-solver feasibility tolerance
EXPORT_FORMAT_VERSION = 1


def variant_dir_name(variant: str, R: str | None, quick: bool = False, tensor_variant: str = "all") -> str:
    """output/lp_json/<B>/<this>/ ; --quick exports go to a separate *_quick dir (never clobber a full export).
    For corrbound_s, R is the sketch tag 'r5_c<cols>'. A -d/-e export of a tensor variant other than 'all' gets the
    suffix _<tensor_variant>."""
    if variant == "lpbound":
        name = variant
    elif variant == "corrbound_s":
        name = f"{variant}_{R}"
    else:
        name = f"{variant}_R{R}" + ("" if tensor_variant == "all" else f"_{tensor_variant}")
    return name + ("_quick" if quick else "")


def resolve_R(variant: str, benchmark: str, R: str | None) -> str | None:
    if variant == "lpbound":
        return None
    if variant == "corrbound_s":  # the sketch tag, not a tensor rank
        return f"r5_c{SKETCH_COLS[benchmark]}"
    if variant == "corrbound_e":
        return "9000000"
    return str(R) if R else DEFAULT_R[variant][benchmark]


def parse_query_spec(spec: str | None, all_ids: list[int]) -> list[int]:
    if not spec:
        return all_ids
    keep: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            keep.update(range(int(a), int(b) + 1))
        elif part:
            keep.add(int(part))
    return [q for q in all_ids if q in keep]


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=["joblight", "stats"])
    ap.add_argument("--variant", required=True, choices=["lpbound", "corrbound_d", "corrbound_e", "corrbound_s"])
    ap.add_argument("--R", default=None, help="tensor rank of the k-way pickle (corrbound_d default: stats 15000, "
                    "joblight 250000; corrbound_e is always 9000000; ignored for corrbound_s)")
    ap.add_argument("--tensor-variant", choices=["all", "most_selective"], default="all",
                    help="-d/-e: tensor variant of the GIPs (default all, the estimates of Fig 1; most_selective: the "
                         "LPs of the paper's Table 1 timing runs, exported to <variant>_R<R>_most_selective)")
    ap.add_argument("--out-root", default="output/lp_json", help="root of the LP JSON tree (default output/lp_json)")
    ap.add_argument("--queries", default=None, help="subset of query ids, e.g. '1-5,9' (default: all)")
    ap.add_argument("--quick", action="store_true", help="only the first 3 queries (smoke test, < 1 min)")
    ap.add_argument("--no-full", action="store_true", help="do not export the full-query LPs (<B>_full layout)")
    ap.add_argument("--verify", choices=["all", "sample", "none"], default="all",
                    help="GLOP + scipy re-solve of the exported LPs: all (default, 1-2 min), sample (3 queries), none")
    ap.add_argument("--db", default=None, help="DuckDB file (default data/duckdb/<B>_duckdb.db)")
    ap.add_argument("--tensor-dir", default="output/tensor_objs",
                    help="directory of the k-way/two-way pickles (default output/tensor_objs)")
    ap.add_argument("--force", action="store_true", help="re-export even if a complete export exists")
    ap.add_argument("--results-dir", default="results/reproduced",
                    help="this script writes only under --out-root; for corrbound_s the full-query estimates are "
                    "compared (informational) with <results-dir>/accuracy_acyclic/<B>/corrbound_s_<B>_r5_c<cols>.csv")
    return ap


def _set_env_and_reexec(args) -> None:
    """Env vars are set here (not by the user); PYTHONHASHSEED=0 makes the JoinGraph pool numbering and
    therefore the exported files deterministic. Re-exec once so the settings apply before numpy loads."""
    os.environ["CORRBOUND_MODE"] = {"lpbound": "lpbound", "corrbound_s": "sketches"}.get(args.variant, "tensor")
    os.environ["BENCHMARK"] = args.benchmark
    os.environ["CORRBOUND_TENSOR_VARIANT"] = args.tensor_variant
    for v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])


def _estimate_retry(cb, sql: str, qid, max_wait_s: float = 900.0):
    """CorrBound.estimate with retries on DuckDB errors (lock held by a concurrent statistics build)."""
    import duckdb

    waited = 0.0
    while True:
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return cb.estimate(input_query_sql=sql, query_id=qid, verbose=False)
        except duckdb.Error as e:  # e.g. 'Could not set lock on file' or a table being rebuilt
            if waited >= max_wait_s:
                raise
            print(f"[export_lps] DuckDB error on {qid} ({str(e).splitlines()[0][:120]}); retrying in 15 s",
                  file=sys.stderr)
            time.sleep(15)
            waited += 15


def _verify(directory, suffix, py, x, solve_scipy, solve_glop, max_violation) -> dict:
    ref, glop = solve_scipy(directory, suffix), solve_glop(directory, suffix)
    if py is None or py != py:  # Python LP not optimal: the re-solves must fail too
        ok = ref != ref and glop != glop
        return {"python": None, "scipy": ref, "glop": glop, "d_scipy": math.nan, "d_glop": math.nan,
                "glop_violation": None, "status": "ok" if ok else "fail"}
    tol = TOL_LOG2 * max(1.0, abs(py))
    d_s, d_g = abs(ref - py), abs(glop - py)
    viol = max_violation(directory, suffix, x) if x is not None else None
    if d_g <= tol and d_s <= tol:
        status = "ok"
    elif d_g <= tol and viol is not None and viol > TOL_LOG2 and ref < py:
        status = "glop_tolerance"
    elif d_g <= tol and d_s <= SOLVER_TOL:
        status = "solver_tolerance"
    else:
        status = "fail"
    return {"python": py, "scipy": ref, "glop": glop, "d_scipy": d_s, "d_glop": d_g, "glop_violation": viol,
            "status": status}


def _log2(x: float) -> float:
    return math.log2(x) if x > 0 else float("-inf")


def _fingerprint(paths) -> dict:
    """{file name: {bytes, mtime}} of the inputs (pickles, DuckDB file); a changed input invalidates an export."""
    return {p.name: {"bytes": p.stat().st_size, "mtime": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))}
            for p in paths if p.exists()}


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    os.chdir(REPO)
    _set_env_and_reexec(args)
    sys.path.insert(0, str(REPO / "src"))

    import pandas as pd

    B, variant = args.benchmark, args.variant
    R = resolve_R(variant, B, args.R)
    sketch = variant == "corrbound_s"
    corr = variant in ("corrbound_d", "corrbound_e")   # tensor GIPs + join corr norms
    quick = args.quick and not args.queries
    tv = args.tensor_variant if corr else "all"
    out = (REPO / args.out_root / B / variant_dir_name(variant, R, quick, tv)).resolve()
    sub_dir, full_dir = out / B, out / f"{B}_full"
    report_path = out / "export_report.json"

    workloads = REPO / "benchmarks" / "workloads" / B
    subq = pd.read_csv(workloads / f"{B}_subqueries.csv", sep="|")
    subq["SubqueryID"] = subq.groupby("QueryID").cumcount() + 1
    full_sqls = [q for q in open(workloads / f"{B}Queries.sql").read().splitlines() if q.strip()]
    all_ids = sorted(int(q) for q in subq.QueryID.unique())
    qids = parse_query_spec(args.queries, all_ids)
    if quick:
        qids = all_ids[:3]
    tensor_dir = (REPO / args.tensor_dir).resolve()
    settings = {"benchmark": B, "variant": variant, "R": R, "corr_norms": corr, "queries": qids,
                "full": not args.no_full, "format_version": EXPORT_FORMAT_VERSION,
                "tensor_dir": os.path.relpath(tensor_dir, REPO) if corr else None}
    if corr:  # the GIPs follow --tensor-variant (via CORRBOUND_TENSOR_VARIANT); an export of another variant is redone
        from corrbound.tensor.tensor import get_tensor_variant

        settings["tensor_variant"] = get_tensor_variant()

    db_file = Path(args.db) if args.db else REPO / "data" / "duckdb" / f"{B}_duckdb.db"
    if sketch:
        sk_dir = REPO / "output" / "sketches"
        need = [sk_dir / f"{B}_hash_{h}_joins.pkl" for h in ("1", "2", "1_2")] + [sk_dir / f"{B}_sketch_meta.json"]
        try:
            settings["sketch_meta"] = json.load(open(need[-1]))
        except (OSError, ValueError):
            settings["sketch_meta"] = {}
    else:
        need = ([tensor_dir / f"dict_vectors_k_way_join_{B}_{R}.pkl", tensor_dir / f"dict_vectors_two_way_join_{B}.pkl"]
                if corr else [])
    if report_path.exists() and not args.force:
        try:
            old = json.load(open(report_path))
            same_inputs = (old.get("pickles") or {}) == _fingerprint(need) and \
                old.get("db_fingerprint", _fingerprint([db_file])) == _fingerprint([db_file])
            if not same_inputs:
                print("[export_lps] the tensor pickles or the DuckDB file changed since the existing export; re-exporting")
            if old.get("settings") == settings and old.get("complete") and same_inputs:
                print(f"[export_lps] {out} is complete ({old['n_lps']} subquery LPs); skipping (use --force to redo)")
                return 0 if old.get("parity_ok", False) else 1
        except (OSError, ValueError, KeyError):
            pass

    # inputs
    if not db_file.exists():
        print(f"[export_lps] missing DuckDB {db_file}; run scripts/setup_data.sh first", file=sys.stderr)
        return 2
    if corr:
        missing = [str(p) for p in need if not p.exists()]
        if missing:
            print(f"[export_lps] missing tensor pickle(s): {missing}\n  build them first with "
                  f"scripts/build_tensors.py --benchmark {B}", file=sys.stderr)
            return 3
    if sketch:
        missing = [str(p) for p in need if not p.exists()]
        meta = settings["sketch_meta"]
        if missing or meta.get("cols") != SKETCH_COLS[B] or meta.get("rows") != 5:
            print(f"[export_lps] need the {B} 5x{SKETCH_COLS[B]} sketches in output/sketches/ (missing: {missing}, "
                  f"meta: {meta}); build them with scripts/run_sketches.py --benchmark {B} "
                  f"(after scripts/setup_sketches.sh)", file=sys.stderr)
            return 3

    for d in (sub_dir, full_dir):
        if d.exists():
            shutil.rmtree(d)
    report_path.unlink(missing_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)

    import duckdb
    import ortools

    from corrbound.acyclic.corrbound import CorrBound
    from corrbound.config.corrbound_config import CorrBoundConfig
    from corrbound.solver.lp_export import (capture_lp_models, max_violation, solve_lp_json, solve_lp_json_glop,
                                            write_lp_json)

    t0 = time.perf_counter()
    if corr:
        import pickle

        import corrbound.tensor.k_way_approx as kwa
        import corrbound.tensor.two_way_approx as twa

        # same as kwa.load_dict_vectors(B, R) / twa.load_dict_vectors(B), but from --tensor-dir
        with open(need[0], "rb") as f:
            kwa.dict_vectors = pickle.load(f)
        with open(need[1], "rb") as f:
            twa.dict_vectors_two_way = pickle.load(f)
        pickles = _fingerprint(need)
    else:
        pickles = _fingerprint(need) if sketch else None
    if sketch:  # as benchmarks/experiments/accuracy_acyclic.py (the CorrBound-s runs of Fig 1 / Table 1)
        import torch

        torch.set_num_threads(4)  # only the LPs are exported here; the sketch GIP time is not measured
        config = CorrBoundConfig(benchmark_name=B, sketch_stats_enabled=True, dot_product_enabled=False,
                                 num_estimates=5, bins=SKETCH_COLS[B])
    else:
        config = CorrBoundConfig(benchmark_name=B, tensor_enabled=corr, join_corr_norms_enabled=corr,
                                 dot_product_enabled=False)
    cb = CorrBound(config)
    cb.db_manager.duckdb_file = str(db_file)
    t_load = time.perf_counter() - t0
    print(f"[export_lps] {B}/{variant_dir_name(variant, R, quick, tv)}: {len(qids)} queries, "
          f"{int(subq.QueryID.isin(qids).sum())} subqueries -> {out} (load {t_load:.1f} s)", file=sys.stderr)

    rows, full_rows, kinds_total, xs, xs_full = [], [], {}, {}, {}
    n_done, t_est = 0, time.perf_counter()
    with capture_lp_models() as models:
        for q in qids:
            g = subq[subq.QueryID == q]
            side = {}
            for l, (_, r) in enumerate(g.iterrows()):
                models.clear()
                est, _, gip_s = _estimate_retry(cb, r.SQL, f"{q}_{int(r.SubqueryID)}")
                if len(models) != 1:
                    raise RuntimeError(f"expected one LP for query {q} subquery {r.SubqueryID}, got {len(models)}")
                lp = models[0]
                write_lp_json(lp, sub_dir, f"{q}_subq_{l}")
                for k, v in lp["row_kinds"].items():
                    kinds_total[k] = kinds_total.get(k, 0) + v
                rows.append({"QueryID": q, "SubqueryID": int(r.SubqueryID), "lattice": l, "Tables": r.Tables,
                             "n_tables": len(str(r.Tables).split()), "estimate": est,
                             "log2_objective": lp["python_log2"], "gip_s": gip_s,
                             "n_vars": len(lp["query_vars"]), "n_shannon": len(lp["shannon_optimized"]),
                             "n_stats": len(lp["query_stats_ineq"])})
                side[str(l)] = {"subquery_id": int(r.SubqueryID), "tables": r.Tables, "python_log2": lp["python_log2"]}
                xs[(q, l)] = lp["python_x"]
                n_done += 1
                if n_done % 100 == 0:
                    el = time.perf_counter() - t_est
                    print(f"[export_lps]   {n_done} LPs, {el:.0f} s", file=sys.stderr)
            with open(sub_dir / f"lattice_points_{q}.txt", "w") as f:
                f.write(f"{len(g)}\n")
            with open(sub_dir / f"subqueries_{q}.json", "w") as f:
                json.dump(side, f, indent=0)
        if not args.no_full:
            for q in qids:
                models.clear()
                est, _, gip_s = _estimate_retry(cb, full_sqls[q - 1], q)
                lp = models[0]
                write_lp_json(lp, full_dir, f"{q}")
                xs_full[q] = lp["python_x"]
                full_rows.append({"QueryID": q, "estimate": est, "log2_objective": lp["python_log2"], "gip_s": gip_s,
                                  "n_vars": len(lp["query_vars"]), "n_shannon": len(lp["shannon_optimized"]),
                                  "n_stats": len(lp["query_stats_ineq"])})
    t_export = time.perf_counter() - t_est

    df = pd.DataFrame(rows)
    dff = pd.DataFrame(full_rows)

    # ---- parity 1: re-solve every exported JSON (a) with GLOP, the Python solver: must give the Python value
    # (same LP); (b) with the scipy/HiGHS reference of docs/LP_JSON_FORMAT.md 3 (= the C++ runner's solver).
    # A (b) difference > tol is labelled 'glop_tolerance' if GLOP's own solution violates an exported row (GLOP
    # stops within its feasibility tolerance) and HiGHS's optimum is the smaller one, else 'solver_tolerance' if
    # <= SOLVER_TOL; (a) must always hold exactly.
    t_ver = time.perf_counter()
    if args.verify == "none":
        ver_q = []
    elif args.verify == "sample":
        sizes = df.groupby("QueryID").size()
        ver_q = sorted({qids[0], int(sizes.idxmax()), qids[-1]})
    else:
        ver_q = qids
    ver = {"sub": [], "full": []}
    for part, frame, directory in (("sub", df, sub_dir), ("full", dff, full_dir)):
        if not len(frame):
            continue
        for col in ("scipy_log2", "glop_json_log2", "check"):
            frame[col] = math.nan if col != "check" else ""
        for i, r in frame[frame.QueryID.isin(ver_q)].iterrows():
            q = int(r.QueryID)
            suffix = f"{q}_subq_{int(r.lattice)}" if part == "sub" else f"{q}"
            x = xs[(q, int(r.lattice))] if part == "sub" else xs_full[q]
            v = _verify(directory, suffix, r.log2_objective, x, solve_lp_json, solve_lp_json_glop, max_violation)
            frame.loc[i, ["scipy_log2", "glop_json_log2", "check"]] = [v["scipy"], v["glop"], v["status"]]
            ver[part].append({"QueryID": q, "lattice": int(r.lattice) if part == "sub" else None, **v})
    t_ver = time.perf_counter() - t_ver
    df.to_csv(out / "python_estimates.csv", index=False, float_format="%.17g")
    if len(dff):
        dff.to_csv(out / "python_estimates_full.csv", index=False, float_format="%.17g")

    def _ver_summary(items):
        fin = [it for it in items if it["d_scipy"] == it["d_scipy"]]
        return {"lps_checked": len(items),
                "glop_json_vs_python_max_abs_log2_diff": max((it["d_glop"] for it in fin), default=None),
                "scipy_vs_python_max_abs_log2_diff": max((it["d_scipy"] for it in fin), default=None),
                "n_ok": sum(it["status"] == "ok" for it in items),
                "n_glop_tolerance": sum(it["status"] == "glop_tolerance" for it in items),
                "n_solver_tolerance": sum(it["status"] == "solver_tolerance" for it in items),
                "glop_tolerance_cases": [{k: it[k] for k in ("QueryID", "lattice", "python", "scipy", "glop_violation")}
                                         for it in items if it["status"] == "glop_tolerance"][:30],
                "failures": [it for it in items if it["status"] == "fail"][:20]}

    # ---- parity 2: full query == subquery covering all relations
    cover = {"n": 0, "max_abs_log2_diff": 0.0, "n_over_tol": 0, "queries_without_covering_subquery": []}
    if len(dff):
        for _, r in dff.iterrows():
            q = int(r.QueryID)
            n_rel = full_sqls[q - 1].upper().split(" FROM ")[1].split(" WHERE ")[0].count(",") + 1
            g = df[(df.QueryID == q) & (df.n_tables == n_rel)]
            if len(g) != 1:
                cover["queries_without_covering_subquery"].append(q)
                continue
            d = abs(float(g.log2_objective.iloc[0]) - float(r.log2_objective))
            cover["n"] += 1
            cover["max_abs_log2_diff"] = max(cover["max_abs_log2_diff"], d)
            cover["n_over_tol"] += int(d > TOL_LOG2 * max(1.0, abs(r.log2_objective)))

    # ---- info (CorrBound-s): Python full-query estimates vs the reproduced accuracy CSV of the same sketches
    vs_acc = []
    acc_csv = (REPO / args.results_dir / "accuracy_acyclic" / B / f"corrbound_s_{B}_{R}.csv").resolve()
    if sketch and len(dff) and acc_csv.exists():
        pp = pd.read_csv(acc_csv)
        col = [c for c in pp.columns if c.endswith("_Estimate")][0]
        m = dff.merge(pp[["QueryID", col]], on="QueryID")
        dl = [abs(_log2(a) - _log2(b)) for a, b in zip(m.estimate, m[col])]
        vs_acc.append({"accuracy_csv": os.path.relpath(acc_csv, REPO), "n": len(m),
                       "n_within_1e-9_log2": int(sum(d <= 1e-9 for d in dl)),
                       "n_within_1e-6_log2": int(sum(d <= 1e-6 for d in dl)),
                       "max_abs_log2_diff": max(dl) if dl else None})

    n_nonopt = int(df.log2_objective.isna().sum())
    n_fail = sum(it["status"] == "fail" for part in ver.values() for it in part)
    if sketch:
        # informational only: the sketch code picks its hash sketches by the table order of the SQL text, and the
        # covering subquery lists the tables in another order than the full query (e.g. JOBlight Q28), so the two
        # CorrBound-s estimates of the same join can differ; the LPs themselves are re-solved exactly (parity 1)
        cover["note"] = "not a parity check for corrbound_s (sketch estimates depend on the table order of the SQL)"
    parity_ok = n_fail == 0 and (cover["n_over_tol"] == 0 or sketch)
    report = {
        "settings": settings,
        "complete": True,
        "parity_ok": parity_ok,
        "n_queries": len(qids),
        "n_lps": len(df),
        "n_full_lps": len(dff),
        "n_python_not_optimal": n_nonopt,
        "row_kinds_total": kinds_total,
        "lp_size": {"vars_max": int(df.n_vars.max()), "rows_mean": float((df.n_shannon + df.n_stats).mean()),
                    "rows_max": int((df.n_shannon + df.n_stats).max())},
        "verify": {"queries_checked": len(ver_q), "tol_abs_log2": TOL_LOG2,
                   "subqueries": _ver_summary(ver["sub"]), "full_queries": _ver_summary(ver["full"])},
        "full_vs_covering_subquery": cover,
        "python_full_vs_accuracy_csv": vs_acc,
        "timing_s": {"load": round(t_load, 2), "estimate_and_export": round(t_export, 2),
                     "verify": round(t_ver, 2)},
        "python_gip_ms_mean_full_queries": float(dff.gip_s.mean() * 1000) if len(dff) and (corr or sketch) else None,
        "db_file": os.path.relpath(db_file, REPO),
        "db_fingerprint": _fingerprint([db_file]),
        "pickles": pickles,
        "versions": {"duckdb": duckdb.__version__, "ortools": ortools.__version__, "python": sys.version.split()[0]},
        "load_avg": os.getloadavg(),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(report_path, "w") as f:
        json.dump(report, f, indent=1)
    vs = report["verify"]["subqueries"]
    print(f"[export_lps] {len(df)} subquery LPs + {len(dff)} full LPs in {t_export:.1f} s; re-solved {vs['lps_checked']} "
          f"subquery LPs: GLOP(JSON) vs Python max |dlog2| {vs['glop_json_vs_python_max_abs_log2_diff']}, scipy/HiGHS vs "
          f"Python max {vs['scipy_vs_python_max_abs_log2_diff']} ({vs['n_ok']} ok, {vs['n_glop_tolerance']} GLOP-tolerance, "
          f"{vs['n_solver_tolerance']} solver-tolerance, "
          f"{n_fail} fail incl. full); full==covering subquery max {cover['max_abs_log2_diff']:.2e}"
          f"{' (info only for sketches: table order)' if sketch else ''}; "
          f"not optimal in Python: {n_nonopt}")
    for vp in vs_acc:
        print(f"[export_lps] Python full-query estimates vs {vp['accuracy_csv']}: {vp['n_within_1e-9_log2']}/{vp['n']} "
              f"within 1e-9 log2, {vp['n_within_1e-6_log2']} within 1e-6, max {vp['max_abs_log2_diff']:.2e} (info)")
    print(f"[export_lps] report: {os.path.relpath(report_path, REPO)}  parity_ok={parity_ok}")
    return 0 if parity_ok else 1


if __name__ == "__main__":
    sys.exit(main())
