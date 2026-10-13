"""End-to-end PostgreSQL evaluation with injected cardinality estimates (paper Fig 5 and Table 3).

For every JOBlight query and every estimator, the estimates of ALL connected subqueries are
injected with pg_hint_plan ``Rows(alias ... #N)`` hints and ``SELECT COUNT(*) FROM ...`` is
executed with a statement timeout; the client wall-clock time (planning + execution) is
recorded. ``postgres`` = no hints (native estimator).

Subquery estimates (one file per method, 696 subqueries of the 70 queries):
  CorrBound-d   <results-dir>/accuracy_acyclic/joblight/subqueries/corrbound_d_joblight_R<R>_subqueries.csv
                (reproduce.sh --core/--full writes it); if it is missing, the estimates are computed
                with the Python path and cached in <results-dir>/evaluation_time/joblight/subqueries/.
  other methods <results-dir>/accuracy_acyclic/joblight/subqueries/<method>_joblight_subqueries.csv
                if present, else results/paper/accuracy_acyclic/joblight/subqueries/ (TrueCard =
                true cardinalities; LpBound and the other baselines).

Outputs (``<results-dir>/evaluation_time/joblight/``; ``<tag>`` = ``_parallel_off`` for
``--parallel off``, empty by default):
  <method>_evaluation_time<tag>.csv        QueryID,Runtime   (mean over runs, seconds)  [Fig 5]
  <method>_evaluation_time<tag>_runs.csv   QueryID,Run,Runtime,Status,Load1,Timestamp  (all runs)
  evaluation_run_info<tag>.json            settings, server version, load averages, hint check,
                                           Fig 5 bucket summary (this run and results/paper)
  q68_plans.json / .md                     [Table 3] plans + times, parallelism off and on

The evaluation is resumable: (method, query, run) triples already in the *_runs.csv files are
skipped. Use ``--fresh`` to start over.

Run from the repository root:
  python -m benchmarks.experiments.evaluation_time --help
  python scripts/run_postgres_evaluation.py --quick
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import json
import os
import platform
import re
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (REPO_ROOT, REPO_ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
os.environ.setdefault("CORRBOUND_MODE", "lpbound")
os.environ.setdefault("BENCHMARK", "joblight")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd  # noqa: E402

from corrbound.config.paths import CorrBoundPaths  # noqa: E402
from benchmarks.experiments.utils import postgres_utils as pgu  # noqa: E402

BENCHMARK = "joblight"
DEFAULT_METHODS = ["truecardinality", "corrbound_d", "lpbound", "postgres"]
DISPLAY = {"truecardinality": "TrueCard", "corrbound_d": "CorrBound-d", "lpbound": "LpBound",
           "postgres": "Postgres", "safebound": "SafeBound", "dbx": "DbX",
           "factorjoin": "FactorJoin", "bayescard": "BayesCard"}
# short TrueCard runtimes in the paper; 68 is the Table 3 query
QUICK_QUERIES = [1, 2, 3, 4, 15, 31, 68]
JOBLIGHT_TABLES = ["title", "movie_info", "movie_info_idx", "movie_companies", "movie_keyword", "cast_info"]
FIG5_BUCKETS = [(0, 0.1, "<=0.1s"), (0.1, 1, "(0.1s,1s]"), (1, 10, "(1s,10s]"),
                (10, 100, "(10s,100s]"), (100, float("inf"), ">100s")]

# Paper, Table 3 (JOBlight-Q68, PostgreSQL 13.14). Transcribed from the PDF.
PAPER_TABLE3 = [
    {"estimator": "truecardinality", "parallel": "off", "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, NL", "time_s": 0.186},
    {"estimator": "corrbound_d", "parallel": "off", "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, HASH(mk,t,ci,mi)", "time_s": 0.409},
    {"estimator": "lpbound", "parallel": "off", "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, HASH(mc)", "time_s": 0.759},
    {"estimator": "postgres", "parallel": "off", "join_order": "mk,mc,t,mi,ci", "join_operators": "NL, NL, NL, NL", "time_s": 4.291},
    {"estimator": "truecardinality", "parallel": "on", "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, NL", "time_s": 0.194},
    {"estimator": "corrbound_d", "parallel": "on", "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, pHASH(mk,t,ci,mi)", "time_s": 0.459},
    {"estimator": "lpbound", "parallel": "on", "join_order": "mk,t,ci,mi,mc", "join_operators": "NL, NL, NL, pHASH(mc)", "time_s": 0.675},
    {"estimator": "postgres", "parallel": "on", "join_order": "mk,mc,t,mi,ci", "join_operators": "NL, NL, NL, NL", "time_s": 4.268},
]


# ─────────────────────────────────────────────────────────────────────────────
# inputs
# ─────────────────────────────────────────────────────────────────────────────
def parse_query_ids(spec: str) -> list[int]:
    """'1-70' / '1,5,68' / '1-10,68' -> sorted ids."""
    ids = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            ids.update(range(int(a), int(b) + 1))
        else:
            ids.add(int(part))
    return sorted(ids)


def load_queries(benchmark: str = BENCHMARK) -> dict[int, str]:
    path = CorrBoundPaths.WORKLOADS_DIR / benchmark / f"{benchmark}Queries.sql"
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    return {i + 1: ln for i, ln in enumerate(lines)}


def query_aliases(sql: str) -> set[str]:
    m = re.search(r"\bFROM\b(.+?)\bWHERE\b", sql, re.IGNORECASE | re.DOTALL)
    return {a.lower() for a in re.findall(r"\bAS\s+(\w+)", m.group(1), re.IGNORECASE)}


def subquery_file(method: str, results_dir: Path, corrbound_R: int,
                  compute_missing: bool = True) -> Path | None:
    """Per-subquery estimate CSV for a method (None for native postgres).

    <results-dir>/accuracy_acyclic/joblight/subqueries/<file> if present, else
    <results-dir>/evaluation_time/joblight/subqueries/<file>. For corrbound_d that file is
    computed with the Python path if missing (~25-35 s); the other methods (TrueCard, LpBound,
    baselines) use results/paper/accuracy_acyclic/joblight/subqueries/<file> instead.
    """
    if method == "postgres":
        return None
    name = (f"corrbound_d_{BENCHMARK}_R{corrbound_R}_subqueries.csv" if method == "corrbound_d"
            else f"{method}_{BENCHMARK}_subqueries.csv")
    for cand in (results_dir / "accuracy_acyclic" / BENCHMARK / "subqueries" / name,
                 results_dir / "evaluation_time" / BENCHMARK / "subqueries" / name):
        if cand.exists():
            return cand
    if method == "corrbound_d":
        if not compute_missing:
            raise FileNotFoundError(f"no {name} under {results_dir}")
        out = results_dir / "evaluation_time" / BENCHMARK / "subqueries" / name
        compute_corrbound_subqueries(corrbound_R, out)
        return out
    paper = CorrBoundPaths.RESULTS_DIR / "paper" / "accuracy_acyclic" / BENCHMARK / "subqueries" / name
    if paper.exists():
        print(f"[info] no {name} under {results_dir}; using {paper.relative_to(CorrBoundPaths.PROJ_ROOT_DIR)}")
        return paper
    raise FileNotFoundError(f"no {name} under {results_dir} or {paper.parent}")


TENSOR_DIR_OVERRIDE: list = []


def find_tensor_pickles(R: int):
    """k-way + two-way JOBlight pickles: --tensor-dir if given, else output/tensor_objs."""
    base = CorrBoundPaths.OUTPUT_DIR / "tensor_objs"
    dirs = [Path(d) for d in TENSOR_DIR_OVERRIDE] or [base]
    names = (f"dict_vectors_k_way_join_{BENCHMARK}_{R}.pkl", f"dict_vectors_two_way_join_{BENCHMARK}.pkl")
    for d in dirs:
        if all((d / n).exists() for n in names):
            return d / names[0], d / names[1]
    raise FileNotFoundError(f"tensor pickles {names} not found in {[str(d) for d in dirs]}")


def compute_corrbound_subqueries(R: int, out_path: Path) -> Path:
    """CorrBound-d estimates of all connected subqueries (benchmarks/workloads/joblight/
    joblight_subqueries.csv, 696 rows) with the Python path: sqlparse join graph ->
    DuckDB statistics -> CompressedTensor GIP -> Berge LP. Needs data/duckdb/joblight_duckdb.db
    (with statistics) and output/tensor_objs/dict_vectors_{k_way_join_joblight_<R>,two_way_join_joblight}.pkl."""
    import contextlib
    import io

    os.environ["CORRBOUND_MODE"] = "tensor"
    os.environ["BENCHMARK"] = BENCHMARK
    import corrbound.tensor.k_way_approx as kwa
    import corrbound.tensor.tensor as tt
    import corrbound.tensor.two_way_approx as twa
    from corrbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
    from corrbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
    from corrbound.config.benchmark_schema import load_benchmark_schema
    from corrbound.config.corrbound_config import CorrBoundConfig
    from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
    from corrbound.join_corr.sql_corr_norms_fetcher import fetch_corr_norms
    from corrbound.native import to_estimation_sql
    from corrbound.solver.main import run_solver

    t0 = time.perf_counter()
    config = CorrBoundConfig(benchmark_name=BENCHMARK, tensor_enabled=True, join_corr_norms_enabled=True)
    schema = load_benchmark_schema(config)
    dbm = DatabaseManager(schema)
    if not os.path.exists(dbm.duckdb_file):
        raise FileNotFoundError(f"{dbm.duckdb_file} missing (scripts/setup_data.sh + statistics build)")
    import pickle

    kpath, tpath = find_tensor_pickles(R)
    with open(kpath, "rb") as f:
        kwa.dict_vectors = pickle.load(f)          # = kwa.load_dict_vectors, from the chosen dir
    with open(tpath, "rb") as f:
        twa.dict_vectors_two_way = pickle.load(f)  # = twa.load_dict_vectors
    print(f"[subq] tensor pickles: {kpath}, {tpath}")
    tensor = tt.CompressedTensor(schema, dbm)
    con = dbm.create_or_load_db(read_only=True)
    sub = pd.read_csv(CorrBoundPaths.WORKLOADS_DIR / BENCHMARK / f"{BENCHMARK}_subqueries.csv", sep="|")
    print(f"[subq] computing CorrBound-d (R={R}) estimates of {len(sub)} subqueries with the Python path ...", flush=True)
    rows = []
    sink = io.StringIO()
    for i, (qid, tables, sql) in enumerate(zip(sub["QueryID"], sub["Tables"], sub["SQL"])):
        with contextlib.redirect_stdout(sink):
            jg = parse_sql_query_to_join_graph(to_estimation_sql(sql), schema)
            st = fetch_statistics_for_query(config, dbm, jg)
            dots, _, _ = tensor.fetch_tensor_estimates(jg, debug_timing=False)
            corr = fetch_corr_norms(con, jg, config.p_max)
            est, _ = run_solver(jg, st, dots, corr, method="berge")
        sink.seek(0)
        sink.truncate()
        rows.append((int(qid), i + 1, tables, float(est)))
    con.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["QueryID", "SubqueryID", "Tables", "corrbound_Estimate"]).to_csv(out_path, index=False)
    print(f"[subq] wrote {out_path} ({len(rows)} rows) in {time.perf_counter() - t0:.1f} s", flush=True)
    return out_path


ESTIMATE_FILES: dict[str, str] = {}


def load_hints(method, results_dir, corrbound_R, queries) -> dict[int, list]:
    """QueryID -> list[JoinHint]; {} lists for native postgres."""
    path = subquery_file(method, results_dir, corrbound_R)
    ESTIMATE_FILES[method] = str(path.relative_to(CorrBoundPaths.PROJ_ROOT_DIR)
                                 if path is not None and path.is_relative_to(CorrBoundPaths.PROJ_ROOT_DIR)
                                 else path) if path is not None else "none (native estimator)"
    if path is None:
        return {q: [] for q in queries}
    df = pd.read_csv(path)
    est_cols = [c for c in df.columns if c.endswith("_Estimate")]
    if len(est_cols) != 1:
        raise ValueError(f"{path}: expected exactly one *_Estimate column, got {est_cols}")
    col = est_cols[0]
    if df[col].isna().any():
        raise ValueError(f"{path}: NaN estimates")
    out = {q: [] for q in queries}
    for qid, tables, est in zip(df["QueryID"], df["Tables"], df[col]):
        qid = int(qid)
        if qid not in out:
            continue
        aliases = [t.lower() for t in str(tables).split()]
        unknown = set(aliases) - query_aliases(queries[qid])
        if unknown:
            raise ValueError(f"{path}: Q{qid} subquery {tables} has aliases {unknown} not in the query")
        out[qid].append(pgu.JoinHint(aliases, float(est)))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# bookkeeping
# ─────────────────────────────────────────────────────────────────────────────
RUNS_HEADER = ["QueryID", "Run", "Runtime", "Status", "Load1", "Timestamp"]


def load_sample(label: str) -> dict:
    try:
        up = subprocess.run(["uptime"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        up = None
    return {"when": label, "time": _dt.datetime.now().isoformat(timespec="seconds"),
            "loadavg_1_5_15": [round(x, 2) for x in os.getloadavg()], "uptime": up}


def read_runs(path: Path) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=RUNS_HEADER)
    return pd.read_csv(path)


def write_means(runs_path: Path, mean_path: Path) -> int:
    df = read_runs(runs_path)
    if df.empty:
        return 0
    mean = df.groupby("QueryID", as_index=False)["Runtime"].mean().sort_values("QueryID")
    mean.to_csv(mean_path, index=False)
    return len(mean)


def fig5_summary(eval_dir: Path, tag: str, methods: list[str]) -> dict:
    """Median of Runtime(method)/Runtime(TrueCard) per TrueCard runtime bucket, for the
    reproduced files and for the shipped TrueCard, LpBound and Postgres files of results/paper
    (PostgreSQL 13.14)."""

    paper_dir = CorrBoundPaths.RESULTS_DIR / "paper" / "evaluation_time" / BENCHMARK
    paper_tc_path = paper_dir / "truecardinality_evaluation_time.csv"
    paper_tc = pd.read_csv(paper_tc_path).set_index("QueryID")["Runtime"] if paper_tc_path.exists() else None

    def summarize(d: Path, suffix: str, bucket_tc=None) -> dict | None:
        """bucket_tc: TrueCard times that define the buckets (default: the same directory's)."""
        tc_path = d / f"truecardinality_evaluation_time{suffix}.csv"
        if not tc_path.exists():
            return None
        tc = pd.read_csv(tc_path).set_index("QueryID")["Runtime"]
        btc = tc if bucket_tc is None else bucket_tc
        res = {}
        for m in methods:
            if m == "truecardinality":
                continue
            p = d / f"{m}_evaluation_time{suffix}.csv"
            if not p.exists():
                continue
            rt = pd.read_csv(p).set_index("QueryID")["Runtime"]
            common = tc.index.intersection(rt.index).intersection(btc.index)
            rel = rt[common] / tc[common]
            buckets = {}
            for lo, hi, label in FIG5_BUCKETS:
                sel = [q for q in common if lo < btc[q] <= hi] if lo > 0 else [q for q in common if btc[q] <= hi]
                vals = rel[sel]
                buckets[label] = {"n": int(len(vals)),
                                  "median_rel": (round(float(vals.median()), 4) if len(vals) else None),
                                  "max_rel": (round(float(vals.max()), 4) if len(vals) else None)}
            res[m] = {"n_queries": int(len(common)), "buckets": buckets,
                      "faster_than_truecard_5pct": int((rel < 0.95).sum()),
                      "slower_than_truecard_5pct": int((rel > 1.05).sum())}
        return res

    def cb_vs_lp(d: Path, suffix: str) -> dict | None:
        """CorrBound-d vs LpBound per query (negligible = within 5% or 5 ms), max runtime ratio
        LpBound/CorrBound-d for TrueCard <= 0.1 s and > 1 s."""
        paths = {m: d / f"{m}_evaluation_time{suffix}.csv" for m in ("corrbound_d", "lpbound", "truecardinality")}
        if not all(p.exists() for p in paths.values()):
            return None
        rt = {m: pd.read_csv(p).set_index("QueryID")["Runtime"] for m, p in paths.items()}
        qs = rt["corrbound_d"].index.intersection(rt["lpbound"].index).intersection(rt["truecardinality"].index)
        cb, lp, tc = rt["corrbound_d"][qs], rt["lpbound"][qs], rt["truecardinality"][qs]
        diff = (cb - lp).abs()
        negligible = (diff <= 0.005) | (diff <= 0.05 * pd.concat([cb, lp], axis=1).min(axis=1))
        speed = lp / cb
        short, long_ = speed[tc <= 0.1], speed[tc > 1]
        return {"n_queries": int(len(qs)),
                "corrbound_d_faster": int(((cb < lp) & ~negligible).sum()),
                "lpbound_faster": int(((lp < cb) & ~negligible).sum()),
                "negligible": int(negligible.sum()),
                "max_speedup_over_lpbound_tc_le_0.1s": round(float(short.max()), 2) if len(short) else None,
                "max_speedup_over_lpbound_tc_gt_1s": round(float(long_.max()), 2) if len(long_) else None}

    return {"reproduced": summarize(eval_dir, tag),
            "reproduced_in_paper_buckets": (summarize(eval_dir, tag, paper_tc) if paper_tc is not None else None),
            "paper_files": summarize(paper_dir, ""),
            "corrbound_d_vs_lpbound": cb_vs_lp(eval_dir, tag)}


def print_fig5_summary(summary: dict) -> None:
    if summary.get("corrbound_d_vs_lpbound"):
        print(f"\nCorrBound-d vs LpBound: {json.dumps(summary['corrbound_d_vs_lpbound'])}")
    for which in ("reproduced", "reproduced_in_paper_buckets", "paper_files"):
        s = summary.get(which)
        if not s:
            continue
        print(f"\nFig 5 ({which}): median Runtime/TrueCard per TrueCard bucket (n)")
        labels = [b[2] for b in FIG5_BUCKETS]
        print(f"  {'method':<14}" + "".join(f"{lab:>18}" for lab in labels))
        for m, r in s.items():
            cells = []
            for lab in labels:
                b = r["buckets"][lab]
                cells.append(f"{b['median_rel']:.2f} ({b['n']})" if b["n"] else "-")
            print(f"  {DISPLAY.get(m, m):<14}" + "".join(f"{c:>18}" for c in cells))


# ─────────────────────────────────────────────────────────────────────────────
# experiment parts
# ─────────────────────────────────────────────────────────────────────────────
def session_kwargs(args, parallel: bool) -> dict:
    return dict(parallel=parallel, workers_per_gather=args.workers_per_gather, work_mem=args.work_mem,
                effective_cache_size=args.effective_cache_size,
                max_parallel_workers=args.max_parallel_workers, jit=args.jit, memoize=args.memoize,
                statement_timeout_s=args.timeout)


def check_hints(conn, args, count_sql, hints_by_method, qids) -> dict:
    """EXPLAIN (no ANALYZE, serial) and compare the top join's Plan Rows with the hinted
    full-query estimate -> proves pg_hint_plan applied the Rows() hints."""
    pgu.apply_session_settings(conn, **session_kwargs(args, parallel=False))
    report = {}
    for m, hints in hints_by_method.items():
        if m == "postgres":
            continue
        bad, checked = [], 0
        for q in qids:
            full = [h for h in hints[q] if set(h.tables) == query_aliases(count_sql[q])]
            if not full:
                continue
            want = float(full[0].rows())
            got = pgu.top_join_rows(pgu.explain(conn, count_sql[q], hints[q], analyze=False))
            checked += 1
            if got is None or abs(got - want) > max(1.0, 1e-3 * want):
                bad.append({"query": q, "hinted": want, "plan_rows": got})
        report[m] = {"checked": checked, "not_applied": bad}
        status = "OK" if not bad else f"{len(bad)} NOT APPLIED, e.g. {bad[:3]}"
        print(f"[hint-check] {m}: full-query Rows() hint applied on {checked - len(bad)}/{checked} queries -> {status}")
    return report


def run_evaluation(conn, args, queries, count_sql, hints_by_method, eval_dir: Path, tag: str, info: dict):
    qids = args.query_ids
    runs_paths = {m: eval_dir / f"{m}_evaluation_time{tag}_runs.csv" for m in args.methods}
    mean_paths = {m: eval_dir / f"{m}_evaluation_time{tag}.csv" for m in args.methods}
    done = set()
    for m, p in runs_paths.items():
        df = read_runs(p)
        done.update((m, int(q), int(r)) for q, r in zip(df["QueryID"], df["Run"]))
    pending = [(r, q, m) for r in range(1, args.num_runs + 1) for q in qids for m in args.methods
               if (m, q, r) not in done]
    total = len(args.methods) * len(qids) * args.num_runs
    print(f"[eval] {total - len(pending)}/{total} (method,query,run) triples already recorded; {len(pending)} to go")
    if not pending:
        for m in args.methods:
            write_means(runs_paths[m], mean_paths[m])
        return conn

    settings = pgu.apply_session_settings(conn, **session_kwargs(args, parallel=(args.parallel == "on")))
    info["session_settings_eval"] = settings
    info.setdefault("load_samples", []).append(load_sample("eval start"))

    if args.warmup:
        warm_m = "truecardinality" if "truecardinality" in hints_by_method else args.methods[0]
        warm_q = sorted({q for _, q, _ in pending})
        t0 = time.perf_counter()
        for q in warm_q:
            pgu.execute_timed(conn, count_sql[q], hints_by_method[warm_m][q])
        print(f"[eval] warm-up: {len(warm_q)} queries with {warm_m} hints in {time.perf_counter() - t0:.1f} s")

    files = {}
    try:
        for m, p in runs_paths.items():
            new = not p.exists() or p.stat().st_size == 0
            files[m] = open(p, "a", newline="")
            if new:
                csv.writer(files[m]).writerow(RUNS_HEADER)
                files[m].flush()
        pending_set = set(pending)
        t_start = time.perf_counter()
        n_done = 0
        for r in range(1, args.num_runs + 1):
            if not any((r, q, m) in pending_set for q in qids for m in args.methods):
                continue
            if pgu.reset_cache(args.reset_cache_cmd):
                conn = _reconnect(conn, args)
                pgu.apply_session_settings(conn, **session_kwargs(args, parallel=(args.parallel == "on")))
            info["load_samples"].append(load_sample(f"run {r} start"))
            for qi, q in enumerate(qids):
                # rotate the estimator order per (run, query): the first execution after switching
                # queries is slower for millisecond queries, so no estimator is always first
                k = (r - 1 + qi) % len(args.methods)
                for m in args.methods[k:] + args.methods[:k]:
                    if (r, q, m) not in pending_set:
                        continue
                    secs, status, _ = pgu.execute_timed(conn, count_sql[q], hints_by_method[m][q])
                    if status == "timeout":
                        secs = float(args.timeout)
                    csv.writer(files[m]).writerow([q, r, f"{secs:.6f}", status, f"{os.getloadavg()[0]:.2f}",
                                                   _dt.datetime.now().isoformat(timespec="seconds")])
                    files[m].flush()
                    n_done += 1
                    if args.verbose or status != "ok":
                        print(f"  run {r} Q{q:<3} {m:<16} {secs:9.3f} s {status}", flush=True)
                for m in args.methods:
                    write_means(runs_paths[m], mean_paths[m])
                el = time.perf_counter() - t_start
                print(f"[eval] run {r}/{args.num_runs} Q{q} done; {n_done}/{len(pending)} triples, "
                      f"{el / 60:.1f} min elapsed, load1 {os.getloadavg()[0]:.1f}", flush=True)
            info["load_samples"].append(load_sample(f"run {r} end"))
    finally:
        for f in files.values():
            f.close()
    for m in args.methods:
        write_means(runs_paths[m], mean_paths[m])
    return conn


def _reconnect(conn, args):
    try:
        conn.close()
    except Exception:  # noqa: BLE001
        pass
    return pgu.connect(args.host, args.port, args.dbname, args.user)


def run_plans(conn, args, queries, count_sql, hints_by_method, eval_dir: Path, info: dict) -> None:
    """Table 3: EXPLAIN (ANALYZE, FORMAT JSON) + timed plain executions per estimator, with
    max_parallel_workers_per_gather = 0 ('off') and = --workers-per-gather ('on')."""
    rows = []
    for par in args.plan_parallel:
        settings = pgu.apply_session_settings(conn, **session_kwargs(args, parallel=(par == "on")))
        info.setdefault("session_settings_plans", {})[par] = settings
        for q in args.plan_queries:
            for m in args.methods:
                hints = hints_by_method[m][q]
                try:
                    ex = pgu.explain(conn, count_sql[q], hints, analyze=True)  # also warms the cache
                except pgu.psycopg2.errors.QueryCanceled:  # statement_timeout: plan without ANALYZE
                    ex = pgu.explain(conn, count_sql[q], hints, analyze=False)
                    ex["Execution Time"] = float("nan")
                    ex["Planning Time"] = float("nan")
                summ = pgu.summarize_plan(ex)
                times, statuses = [], []
                for _ in range(args.plan_runs):
                    secs, status, _ = pgu.execute_timed(conn, count_sql[q], hints)
                    times.append(round(secs, 6))
                    statuses.append(status)
                row = {
                    "query": q, "estimator": m, "estimator_label": DISPLAY.get(m, m), "parallel": par,
                    "max_parallel_workers_per_gather": settings.get("max_parallel_workers_per_gather"),
                    "join_order": summ["join_order"], "join_operators": summ["join_operators"],
                    "time_s": round(statistics.mean(times), 4), "time_median_s": round(statistics.median(times), 4),
                    "time_min_s": round(min(times), 4), "runs_s": times, "statuses": statuses,
                    "explain_analyze_execution_s": round(ex["Execution Time"] / 1000.0, 4),
                    "explain_analyze_planning_s": round(ex["Planning Time"] / 1000.0, 4),
                    "has_gather": summ["has_gather"], "has_memoize": summ["has_memoize"],
                    "joins": summ["joins"], "n_hints": len(hints),
                    "hints": pgu.format_hint_block(hints).strip(), "plan": ex["Plan"],
                }
                paper = next((p for p in PAPER_TABLE3 if p["estimator"] == m and p["parallel"] == par), None)
                if paper is not None and q == 68:
                    row["paper"] = paper
                    row["same_join_order_as_paper"] = row["join_order"] == paper["join_order"]
                    row["same_operators_as_paper"] = row["join_operators"] == paper["join_operators"]
                rows.append(row)
                print(f"[plans] Q{q} parallel={par:<3} {DISPLAY.get(m, m):<12} {summ['join_order']:<16} "
                      f"{summ['join_operators']:<34} mean {row['time_s']:.3f} s (EXPLAIN ANALYZE "
                      f"{row['explain_analyze_execution_s']:.3f} s)", flush=True)
    info["load_samples"] = info.get("load_samples", []) + [load_sample("plans end")]
    out = {
        "description": "JOBlight plans/times under injected estimates (paper Table 3). time_s = mean "
                       "client wall clock of SELECT COUNT(*) over plan runs (planning+execution); "
                       "join_operators bottom-up; HASH(x) = hash join building on x; p = parallel-aware.",
        "server": {k: info.get("server_settings", {}).get(k) for k in ("server_version", "pg_hint_plan_extversion", "jit_available")},
        "dbname": info.get("connection", {}).get("dbname"),
        "estimate_files": dict(ESTIMATE_FILES), "plan_runs": args.plan_runs,
        "session_settings": info.get("session_settings_plans"),
        "load_samples": info.get("load_samples", [])[-1:],
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "hint_check": info.get("hint_check"),
        "paper_table3": PAPER_TABLE3,
        "rows": rows,
    }
    json_path = eval_dir / "q68_plans.json"
    json_path.write_text(json.dumps(out, indent=1))
    json_path.with_suffix(".md").write_text(plans_markdown(out))
    print(f"[plans] wrote {json_path} and {json_path.with_suffix('.md').name}")


def plans_markdown(out: dict) -> str:
    lines = [
        "# JOBlight-Q68 plans under injected estimates (paper Table 3)",
        "",
        f"Server: PostgreSQL {out['server'].get('server_version')}, pg_hint_plan "
        f"{out['server'].get('pg_hint_plan_extversion')}, database `{out.get('dbname')}`; "
        f"time = mean of {out['plan_runs']} run(s) of `SELECT COUNT(*)` (client wall "
        "clock); EA = EXPLAIN ANALYZE execution time. Paper: PostgreSQL 13.14.",
        "",
        "| Estimator | Paral. | Join order | Join operators | Time (s) | EA (s) | Paper join order | Paper join operators | Paper time (s) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in out["rows"]:
        p = r.get("paper", {})
        mark_o = "" if not p or r.get("same_join_order_as_paper") else " *"
        mark_p = "" if not p or r.get("same_operators_as_paper") else " *"
        lines.append(f"| {r['estimator_label']} | {r['parallel']} | {r['join_order']}{mark_o} | "
                     f"{r['join_operators']}{mark_p} | {r['time_s']:.3f} | {r['explain_analyze_execution_s']:.3f} | "
                     f"{p.get('join_order', '')} | {p.get('join_operators', '')} | {p.get('time_s', '')} |")
    lines += ["", "`*` = differs from the paper's row.", ""]
    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_postgres_evaluation.py",
        description="PostgreSQL end-to-end evaluation with injected estimates (paper Fig 5 + Table 3). "
                    "Connection: env PGHOST/PGPORT/PGDATABASE/PGUSER/PGPASSWORD (defaults localhost/5432/imdb/"
                    "libpq default) or the --host/--port/--dbname/--user flags. Needs pg_hint_plan.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--benchmark", default=BENCHMARK, choices=[BENCHMARK])
    p.add_argument("--methods", default=",".join(DEFAULT_METHODS),
                   help="comma list; any method with <results-dir> or results/paper "
                        "accuracy_acyclic/joblight/subqueries/<m>_joblight_subqueries.csv, plus corrbound_d and "
                        "'postgres' (native, no hints)")
    p.add_argument("--num-runs", type=int, default=3)
    p.add_argument("--queries", default="1-70", help="query ids, e.g. 1-70 or 1-10,68")
    p.add_argument("--quick", action="store_true",
                   help=f"smoke test: queries {QUICK_QUERIES}, 1 run, 1 plan run (a few minutes)")
    p.add_argument("--corrbound-R", type=int, default=250000, help="rank of the CorrBound-d subquery file")
    p.add_argument("--tensor-dir", default=None, help="directory with the CorrBound-d pickles, used when the "
                   "CorrBound-d subquery estimates are computed here (default: output/tensor_objs)")
    p.add_argument("--parallel", choices=["on", "off"], default="on",
                   help="parallelism for the Fig 5 runs (paper: on); 'off' writes *_parallel_off files")
    p.add_argument("--what", choices=["all", "eval", "plans", "summary"], default="all",
                   help="eval = Fig 5 runs, plans = Table 3 (Q68 EXPLAIN ANALYZE, parallel off and on), "
                        "summary = only print the Fig 5 bucket summary of existing results (no database)")
    p.add_argument("--plan-queries", default="68", help="queries for the plan table")
    p.add_argument("--plan-runs", type=int, default=None, help="timed runs per plan (default: --num-runs)")
    p.add_argument("--plan-parallel", default="off,on", help="parallel settings for the plan table")
    p.add_argument("--timeout", type=float, default=600, help="statement_timeout in seconds; a timed-out "
                   "query is recorded with Runtime = timeout and Status = timeout")
    p.add_argument("--workers-per-gather", type=int, default=2,
                   help="max_parallel_workers_per_gather when parallelism is on (PG13 default 2)")
    p.add_argument("--max-parallel-workers", type=int, default=6, help="paper: 6")
    p.add_argument("--work-mem", default="2GB", help="paper: 2GB")
    p.add_argument("--effective-cache-size", default="32GB", help="paper: 32GB")
    p.add_argument("--jit", choices=["off", "on", "server"], default="off",
                   help="SET jit (PG13's default is on; 'server' leaves the server setting)")
    p.add_argument("--memoize", action="store_true",
                   help="keep Memoize enabled (PG14+; PostgreSQL 13 has no Memoize, so off by default)")
    p.add_argument("--warmup", action=argparse.BooleanOptionalAction, default=True,
                   help="run each pending query once (TrueCard hints) before timing")
    p.add_argument("--check-hints", action=argparse.BooleanOptionalAction, default=True,
                   help="verify with EXPLAIN that the full-query Rows() hint is applied")
    p.add_argument("--analyze", action="store_true", help="run ANALYZE on the six JOBlight tables first "
                   "(changes the native Postgres estimates of this database)")
    p.add_argument("--reset-cache-cmd", default=None,
                   help="optional shell command run before every run (e.g. restarting the container); "
                        "default: env CORRBOUND_PG_RESET_CACHE_CMD or no-op")
    p.add_argument("--fresh", action="store_true", help="delete earlier runs of the selected methods first")
    p.add_argument("--verbose", action="store_true", help="print every execution")
    p.add_argument("--host", default=None)
    p.add_argument("--port", default=None)
    p.add_argument("--dbname", default=None)
    p.add_argument("--user", default=None)
    p.add_argument("--results-dir", default="results/reproduced")
    return p


def _sha1(rel_path) -> str | None:
    import hashlib

    if not rel_path or rel_path.startswith("none"):
        return None
    path = Path(rel_path)
    path = path if path.is_absolute() else CorrBoundPaths.PROJ_ROOT_DIR / path
    return hashlib.sha1(path.read_bytes()).hexdigest()[:12]


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.quick:
        args.query_ids = QUICK_QUERIES
        args.num_runs = 1
        args.plan_runs = args.plan_runs or 1
    else:
        args.query_ids = parse_query_ids(args.queries)
    args.plan_runs = args.plan_runs or args.num_runs
    args.plan_queries = parse_query_ids(args.plan_queries)
    args.plan_parallel = [x.strip() for x in args.plan_parallel.split(",") if x.strip()]

    if args.tensor_dir:
        TENSOR_DIR_OVERRIDE.append(args.tensor_dir)
    results_dir = Path(args.results_dir)
    if not results_dir.is_absolute():
        results_dir = CorrBoundPaths.PROJ_ROOT_DIR / results_dir
    eval_dir = results_dir / "evaluation_time" / BENCHMARK
    eval_dir.mkdir(parents=True, exist_ok=True)
    # file-name tag: '_parallel_off' = no parallelism
    tag = "" if args.parallel == "on" else "_parallel_off"

    if args.what == "summary":
        print_fig5_summary(fig5_summary(eval_dir, tag, args.methods))
        return 0

    queries = load_queries()
    count_sql = {q: pgu.make_sql_count_star(s).rstrip().rstrip(";") for q, s in queries.items()}
    missing = [q for q in args.query_ids + args.plan_queries if q not in queries]
    if missing:
        raise SystemExit(f"unknown query ids {missing}")
    hints_by_method = {m: load_hints(m, results_dir, args.corrbound_R, queries) for m in args.methods}
    if args.warmup and "truecardinality" not in hints_by_method:
        hints_by_method["truecardinality"] = load_hints("truecardinality", results_dir, args.corrbound_R, queries)

    conn = pgu.connect(args.host, args.port, args.dbname, args.user)
    params = pgu.connection_params(args.host, args.port, args.dbname, args.user)
    server = pgu.show_settings(conn)
    print(f"[pg] PostgreSQL {server['server_version']} at {params['host']}:{params['port']} db={params['dbname']}, "
          f"pg_hint_plan {server['pg_hint_plan_extversion']}, shared_buffers {server['shared_buffers']}, "
          f"jit_available {server['jit_available']}")

    info_path = eval_dir / f"evaluation_run_info{tag}.json"
    fingerprint = {"corrbound_R": args.corrbound_R, "dbname": params["dbname"],
                   "server_version": server["server_version"], "parallel": args.parallel,
                   "workers_per_gather": args.workers_per_gather, "max_parallel_workers": args.max_parallel_workers,
                   "work_mem": args.work_mem, "effective_cache_size": args.effective_cache_size,
                   "jit": args.jit, "memoize": args.memoize, "timeout_s": args.timeout,
                   "estimate_files": {m: ESTIMATE_FILES.get(m) for m in args.methods},
                   "estimate_sha1": {m: _sha1(ESTIMATE_FILES.get(m)) for m in args.methods}}
    do_eval = args.what in ("all", "eval")
    info = {}
    if do_eval and info_path.exists():  # a plans-only call does not touch the evaluation run info
        try:
            info = json.loads(info_path.read_text())
        except json.JSONDecodeError:
            info = {}
    if do_eval:
        if args.fresh:
            for m in args.methods:
                for p in (eval_dir / f"{m}_evaluation_time{tag}_runs.csv", eval_dir / f"{m}_evaluation_time{tag}.csv"):
                    p.unlink(missing_ok=True)
            info = {}
        has_runs = any((eval_dir / f"{m}_evaluation_time{tag}_runs.csv").exists() for m in args.methods)
        old_fp = info.get("fingerprint")
        diff = {k: (old_fp.get(k), v) for k, v in fingerprint.items() if old_fp.get(k) != v} if old_fp else {}
        if has_runs and diff:
            raise SystemExit(f"existing runs in {eval_dir} were recorded with different settings {diff}; "
                             f"use --fresh or another --results-dir")
    info.update({"fingerprint": fingerprint, "connection": params, "server_settings": server,
                 "estimate_files": dict(ESTIMATE_FILES),
                 "host": {"hostname": socket.gethostname(), "cpus": os.cpu_count(), "platform": platform.platform()},
                 "methods": args.methods, "queries": args.query_ids, "num_runs": args.num_runs,
                 "note": "Shared, loaded machine possible: see load_samples (uptime) and Load1 in *_runs.csv."})
    info.setdefault("load_samples", []).append(load_sample("start"))

    if args.analyze:
        t0 = time.perf_counter()
        cur = conn.cursor()
        cur.execute("SET statement_timeout = 0")
        for t in JOBLIGHT_TABLES:
            cur.execute(f"ANALYZE {t}")
        cur.close()
        info["analyze_seconds"] = round(time.perf_counter() - t0, 1)
        print(f"[pg] ANALYZE of {len(JOBLIGHT_TABLES)} tables took {info['analyze_seconds']} s")

    def save_info():
        if do_eval:
            info["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
            info_path.write_text(json.dumps(info, indent=1, default=str))

    try:
        if args.check_hints:
            info["hint_check"] = check_hints(conn, args, count_sql, {m: hints_by_method[m] for m in args.methods},
                                             sorted(set(args.query_ids) | set(args.plan_queries)))
        if do_eval:
            conn = run_evaluation(conn, args, queries, count_sql, hints_by_method, eval_dir, tag, info)
            info["fig5_summary"] = fig5_summary(eval_dir, tag, args.methods)
            print_fig5_summary(info["fig5_summary"])
        save_info()
        if args.what in ("all", "plans"):
            run_plans(conn, args, queries, count_sql, hints_by_method, eval_dir, info)
    finally:
        save_info()
        conn.close()
    print(f"[done] outputs in {eval_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
