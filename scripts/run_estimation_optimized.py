#!/usr/bin/env python
"""Optimized (native) CorrBound-d estimation path: per-query timing + estimates.

For every full query of a benchmark (JOBlight 70, STATS 146) this script measures, on the
same machine and under the same load:

  optimized path  libcorrnative.so (src/corrbound/native): native SQL parse, statistics /
                  MCV / histogram lookup, generalized inner products (GIP) in ONE C call,
                  best-of-N (--n-best) per query; the intra-relation correlation norms
                  (STATS only) from the in-memory CorrNormIndex (checked against the DuckDB
                  fetcher on every query, best-of-N); the estimate via NativeEstimator
                  (native statistics -> Python Berge LP).
  Python path     the Python implementation (sqlparse parser, DuckDB statistics fetcher,
                  CompressedTensor GIP, corr norms), best-of-N
                  (--py-reps) per query, interleaved with the native measurement.
  Both paths use the same tensor variant (default "all": every predicate of a relation and the
  unconstrained vector are candidate degree vectors, each 2..5-way inner product is the minimum
  over the candidate combinations); per_query.csv records how many inner products each computes.
  LP              C++ HiGHS runner (corrbound_parallel --parallel): all subqueries of a
                  query solved in parallel, median over --lp-runs runs. It reads the LP JSONs
                  exported from the Python path (output/lp_json/<bench>/corrbound_d_R<R>/);
                  the LPs are the same for both paths, so both use the same LP time.

Outputs (results dir: default results/reproduced; results/quick with --quick or --queries, so a
small run never overwrites a full one):
  estimation_time_optimized/<bench>/per_query.csv
  estimation_time_optimized/<bench>/summary.json
  estimation_time_optimized/<bench>/lp_corrbound_d_<bench>_parallel.csv   (raw C++ runner CSV)

Examples (repo root):
  .venv/bin/python scripts/run_estimation_optimized.py --benchmark stats
  .venv/bin/python scripts/run_estimation_optimized.py --benchmark joblight --quick
  .venv/bin/python scripts/run_estimation_optimized.py --benchmark stats \\
      --sql "SELECT COUNT(*) FROM badges as b, users as u WHERE b.UserId = u.Id AND u.UpVotes>=0;"

The libcorrnative.so library and the blobs in output/native/<bench>/ are built automatically
if missing (bash src/corrbound/native/build.sh; python -m corrbound.native.export_blobs),
and the stat blob is re-exported when the DuckDB DB is newer than it.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import os
import platform
import statistics as pystats
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DEFAULT_R = {"stats": "15000", "joblight": "250000"}
RUNNER = REPO / "src/corrbound/cpp_solver/corrbound_parallel/build/corrbound_parallel"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=["joblight", "stats"])
    ap.add_argument("--R", default=None, help="k-way rank of the tensor (default: joblight 250000, stats 15000)")
    ap.add_argument("--n-best", type=int, default=5, help="native timing: best-of-N calls per query (default 5)")
    ap.add_argument("--py-reps", type=int, default=3,
                    help="Python path timing: best-of-N per query (default 3; 0 = skip the Python path)")
    ap.add_argument("--threads", default="auto",
                    help="OpenMP threads of the native k-way kernels and of the C++ LP runner. 'auto' (default) = "
                         "half of the currently idle hardware threads (nproc - 1-min load average), capped at 24; "
                         "on a loaded machine more threads than idle cores make the timings worse by orders of magnitude")
    ap.add_argument("--quick", action="store_true", help="only the first 10 queries")
    ap.add_argument("--queries", default=None, help="1-based query ids, e.g. '1-20,33' (default: all)")
    ap.add_argument("--results-dir", default=None,
                    help="default results/reproduced, or results/quick with --quick/--queries (relative to the repo root)")
    ap.add_argument("--force", action="store_true",
                    help="let a partial run (--quick, --queries) overwrite the summary.json of a run over all queries")
    ap.add_argument("--sql", default=None,
                    help="estimate ONE query (SQL string) and print the estimate + timing breakdown; writes nothing")
    ap.add_argument("--lp-json-dir", default=None,
                    help="LP JSON root for the C++ runner (default output/lp_json/<bench>/corrbound_d_R<R>, else its "
                         "_quick sibling written by export_lps.py --quick / run_estimation_paper.py --quick)")
    ap.add_argument("--lp-runs", type=int, default=10, help="C++ runner timed runs per query (default 10; median used)")
    ap.add_argument("--lp-invocations", type=int, default=3,
                    help="C++ runner invocations; per query min over invocations of the median over runs (default 3)")
    ap.add_argument("--lp-wait-min", type=float, default=0.0,
                    help="wait up to this many minutes for a complete LP JSON directory (default 0)")
    ap.add_argument("--no-lp", action="store_true", help="skip the C++ LP timing (LP column = pending)")
    ap.add_argument("--no-build", action="store_true", help="do not build libcorrnative.so / blobs if missing")
    ap.add_argument("--tensor-dir", default=None,
                    help="directory of the tensor pickles used by BOTH paths (default output/tensor_objs)")
    ap.add_argument("--tensor-variant", default=None, choices=["all", "most_selective"],
                    help="tensor variant of BOTH paths (default: $CORRBOUND_TENSOR_VARIANT, else 'all')")
    return ap.parse_args(argv)


A = parse_args()
A.results_dir = str(Path(A.results_dir).resolve()) if A.results_dir else \
    str(REPO / ("results/quick" if (A.quick or A.queries) else "results/reproduced"))
if A.lp_json_dir:
    A.lp_json_dir = str(Path(A.lp_json_dir).resolve())
A.tensor_dir = str(Path(A.tensor_dir).resolve()) if A.tensor_dir else str(REPO / "output/tensor_objs")
if str(A.threads) == "auto":
    A.threads_mode = f"auto (nproc {os.cpu_count()}, load1 {os.getloadavg()[0]:.1f})"
    A.threads = max(1, min(24, int((os.cpu_count() - os.getloadavg()[0]) // 2)))
else:
    A.threads_mode = "explicit"
    A.threads = int(A.threads)
# Environment BEFORE numpy/scipy/corrbound are imported.
os.environ["CORRBOUND_MODE"] = "tensor"
os.environ["BENCHMARK"] = A.benchmark
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_WAIT_POLICY"):
    os.environ.pop(_v, None)
os.environ["OPENBLAS_NUM_THREADS"] = "1"   # idle OpenBLAS threads would steal cores from the native kernels
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = str(A.threads)
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))
os.chdir(REPO)


import warnings  # noqa: E402
# numpy's log2 RuntimeWarning for a negative 2-way SVD inner product (JOBlight Q59); identical in both paths.
warnings.filterwarnings("ignore", message="invalid value encountered in log2")


# ----------------------------------------------------------------------------- helpers
def log(*a):
    print(*a, flush=True)


def load_info() -> dict:
    la = os.getloadavg()
    try:
        up = subprocess.run(["uptime"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        up = ""
    return {"loadavg_1_5_15": [round(x, 2) for x in la], "uptime": up, "time": time.strftime("%Y-%m-%d %H:%M:%S")}


def parse_ids(spec: str | None, n: int) -> list[int]:
    if not spec:
        return list(range(1, n + 1))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [q for q in out if 1 <= q <= n]


def stat(xs) -> dict:
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {"n": len(xs), "mean": pystats.fmean(xs), "median": pystats.median(xs), "min": min(xs), "max": max(xs)}


def rel(a, b):
    if a is None or b is None:
        return None
    if a == b:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def _src_info(paths) -> dict:
    return {str(p): [p.stat().st_size, int(p.stat().st_mtime)] if p.exists() else None for p in paths}


def ensure_native(bench: str, R: str, no_build: bool, tensor_dir: str) -> dict:
    """Build libcorrnative.so and the blobs if missing / stale (a sidecar JSON records the inputs
    of each blob: path, size, mtime; any change -> re-export). Returns the provenance."""
    from corrbound.native import LIB_PATH, blob_paths
    if not LIB_PATH.exists():
        if no_build:
            sys.exit(f"{LIB_PATH} missing (run bash src/corrbound/native/build.sh)")
        log(f"[build] {LIB_PATH.name} missing -> bash src/corrbound/native/build.sh")
        subprocess.run(["bash", str(REPO / "src/corrbound/native/build.sh")], check=True)
    stat_blob, tensor_blob = blob_paths(bench, R)
    db = REPO / "data/duckdb" / f"{bench}_duckdb.db"
    kway = Path(tensor_dir) / f"dict_vectors_k_way_join_{bench}_{R}.pkl"
    twoway = Path(tensor_dir) / f"dict_vectors_two_way_join_{bench}.pkl"
    for p in (kway, twoway):
        if not p.exists():
            sys.exit(f"missing tensor pickle {p}: build it with scripts/build_tensors.py --benchmark {bench}"
                     f"{' --quick' if R == DEFAULT_R[bench] else ''} (R={R}), or pass --tensor-dir")
    prov = {"stat": (stat_blob, _src_info([db])), "tensor": (tensor_blob, _src_info([kway, twoway]))}
    out = {}
    for part, (blob, src) in prov.items():
        side = blob.with_suffix(".source.json")
        old = json.loads(side.read_text()) if side.exists() else None
        if not blob.exists() or old != src:
            if no_build:
                sys.exit(f"native {part} blob missing or built from other inputs (python -m corrbound.native.export_blobs)")
            log(f"[build] {part} blob missing/stale -> python -m corrbound.native.export_blobs --only {part}")
            subprocess.run([sys.executable, "-m", "corrbound.native.export_blobs", "--benchmark", bench,
                            "--R", R, "--only", part, "--tensor-dir", tensor_dir], check=True,
                           stdout=subprocess.DEVNULL)
            side.write_text(json.dumps(src))
        out[part] = {"blob": str(blob), "inputs": src}
    return out


def lp_dir_status(lp_root: Path, bench: str, qids: list[int]) -> dict:
    """Which queries have a complete set of subquery LP JSONs under lp_root/<bench>/."""
    d = lp_root / bench
    have, incomplete, n_lps = [], [], 0
    if d.is_dir():
        for q in qids:
            lat = d / f"lattice_points_{q}.txt"
            if not lat.exists():
                continue
            try:
                L = int(lat.read_text().split()[0])
            except Exception:  # noqa: BLE001
                incomplete.append(q)
                continue
            ok = all((d / f"{k}_{q}_subq_{l}.json").exists() for l in range(L)
                     for k in ("shannon_optimized", "query_stats_ineq", "query_vars", "objective_function"))
            (have if ok else incomplete).append(q)
            n_lps += L if ok else 0
    return {"dir": str(d), "complete": have, "incomplete": incomplete, "n_lps": n_lps}


def run_lp_runner(lp_root: Path, bench: str, qids: list[int], out_csv: Path, runs: int, threads: int,
                  invocations: int) -> dict:
    """C++ HiGHS runner, --parallel: per query the wall time (ns) of solving all its subquery LPs in
    parallel. The runner is invoked `invocations` times; per query we take the median over the runs
    of one invocation and then the minimum over invocations (robust against load bursts of the
    shared machine, which hit all consecutive runs of a query). Returns {qid: ms}."""
    if not RUNNER.exists():
        log(f"[lp] {RUNNER} missing -> scripts/build_cpp.sh --only highs,json,runner")
        subprocess.run(["bash", str(REPO / "scripts/build_cpp.sh"), "--only", "highs,json,runner"], check=True)
    st = lp_dir_status(lp_root, bench, qids)
    include = set(qids) & set(st["complete"])
    all_ids = [int(p.stem.rsplit("_", 1)[1]) for p in (lp_root / bench).glob("lattice_points_*.txt")]
    skip = [q for q in range(1, max(all_ids + qids) + 1) if q not in include]   # fixed query set for all invocations
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    tmp = out_csv.with_suffix(".tmp.csv")
    med: dict[int, list[float]] = {}
    rows_out = []
    t0 = time.perf_counter()
    highs = ""
    for inv in range(max(1, invocations)):
        cmd = [str(RUNNER), "--parallel", "--warmup-pass", "--n-runs", str(runs + 1), "--input-dir", str(lp_root),
               "--benchmark", bench, "--output-file", str(tmp)]
        if skip:
            cmd += ["--skip", ",".join(map(str, skip))]
        log(f"[lp] invocation {inv + 1}/{invocations}: corrbound_parallel --parallel --warmup-pass "
            f"({len(st['complete'])} queries, {st['n_lps']} LPs, {runs} runs, OMP {threads})")
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            log(r.stdout[-2000:], r.stderr[-2000:])
            raise RuntimeError(f"corrbound_parallel failed rc={r.returncode}")
        highs = r.stdout.splitlines()[0] if r.stdout else ""
        per_q: dict[int, list[float]] = {}
        with open(tmp) as f:
            for row in csv.DictReader(f):
                q, run = int(row["query_id"]), int(row["run_id"])
                per_q.setdefault(q, []).append(int(row["total_time_ns"]) / 1e6)
                rows_out.append((q, inv * runs + run, int(row["total_time_ns"])))
        for q, v in per_q.items():
            med.setdefault(q, []).append(pystats.median(v))
    tmp.unlink(missing_ok=True)
    with open(out_csv, "w") as f:
        f.write("query_id,run_id,total_time_ns\n")
        for q, run, ns in sorted(rows_out):
            f.write(f"{q},{run},{ns}\n")
    return {"ms": {q: min(v) for q, v in med.items()}, "median_per_invocation_ms": med,
            "wall_s": time.perf_counter() - t0, "highs": highs, "status": st}


# ----------------------------------------------------------------------------- measurement
class Measurer:
    def __init__(self, bench: str, R: str, threads: int, py_reps: int, tensor_dir: str, variant: str | None = None):
        from corrbound.native import NativeEstimator
        self.bench, self.R, self.py_reps = bench, R, py_reps
        t0 = time.perf_counter()
        self.ne = NativeEstimator(bench, R=R, threads=threads, corr_norms=True, variant=variant).load()
        self.variant = self.ne.variant
        self.native_threads = self.ne._lib.nt_set_threads(0)
        self.corr_con = self.ne._duckdb()
        from corrbound.native.corr_index import CorrNormIndex
        c0 = time.perf_counter()
        self.corr_index = CorrNormIndex(self.corr_con, self.ne.p_max)
        self.t_corr_index_load = time.perf_counter() - c0
        self.t_native_load = time.perf_counter() - t0
        from corrbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
        from corrbound.join_corr.sql_corr_norms_fetcher import fetch_corr_norms
        from corrbound.solver.main import run_solver
        self.parse_py, self.fetch_corr_norms, self.run_solver = parse_sql_query_to_join_graph, fetch_corr_norms, run_solver
        self.schema_json = self.ne._schema_json()
        self.t_py_load = None
        if py_reps > 0:
            t0 = time.perf_counter()
            import corrbound.tensor.k_way_approx as kwa
            import corrbound.tensor.two_way_approx as twa
            import corrbound.tensor.tensor as tt
            from corrbound.config.corrbound_config import CorrBoundConfig
            from corrbound.config.benchmark_schema import load_benchmark_schema
            from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
            from corrbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
            self.config = CorrBoundConfig(benchmark_name=bench, tensor_enabled=True, join_corr_norms_enabled=True)
            schema = load_benchmark_schema(self.config)
            self.dbm = DatabaseManager(schema)
            import pickle
            with open(Path(tensor_dir) / f"dict_vectors_k_way_join_{bench}_{R}.pkl", "rb") as f:
                kwa.dict_vectors = pickle.load(f)          # = kwa.load_dict_vectors(bench, R) from tensor_dir
            with open(Path(tensor_dir) / f"dict_vectors_two_way_join_{bench}.pkl", "rb") as f:
                twa.dict_vectors_two_way = pickle.load(f)  # = twa.load_dict_vectors(bench)
            self.tensor = tt.CompressedTensor(schema, self.dbm, variant=self.variant)
            self.py_schema = schema
            self.py_con = self.dbm.create_or_load_db(read_only=True)
            self.fetch_statistics_for_query = fetch_statistics_for_query
            self.t_py_load = time.perf_counter() - t0

    def native(self, sql: str, n_best: int) -> dict:
        return {**self.native_timing(sql, n_best), **self.native_estimate(sql, n_best)}

    def native_timing(self, sql: str, n_best: int) -> dict:
        """parse/fetch/GIP of one nt_fetch call: warm-up call + n_best calls back to back, best kept."""
        ne = self.ne
        t = ne.fetch_raw(sql)                               # warm call
        best = dict(t)
        best_tot = t["parse_us"] + t["fetch_us"] + t["gip_us"]
        best_call = math.inf
        for _ in range(max(1, n_best)):
            c0 = time.perf_counter()
            tt_ = ne.fetch_raw(sql)
            c1 = time.perf_counter()
            best = {k: min(best[k], tt_[k]) for k in best}
            best_tot = min(best_tot, tt_["parse_us"] + tt_["fetch_us"] + tt_["gip_us"])
            best_call = min(best_call, (c1 - c0) * 1e6)
        c = ne.last_counts()
        return {"parse_us": best["parse_us"], "fetch_us": best["fetch_us"], "gip_us": best["gip_us"],
                "native_total_us": best_tot, "native_call_us": best_call,
                "n_ip_2way": c["n_ip_2way"], "n_ip_kway": c["n_ip_kway"], "n_candidates": c["n_candidates"]}

    def native_estimate(self, sql: str, n_best: int) -> dict:
        """Estimate from the native statistics + GIP (Python JoinGraph + Berge LP), and the corr-norm
        lookups: in-memory index (used by the optimized path) vs DuckDB (Python path), best-of-n_best."""
        from corrbound.native import to_estimation_sql
        ne = self.ne
        statistics, dot_stats, _ = ne.fetch(sql)
        p0 = time.perf_counter()
        jg = self.parse_py(to_estimation_sql(sql), self.schema_json)
        p1 = time.perf_counter()
        dots = ne.remap_dot_stats(jg, dot_stats)
        # inner products of the Python path: per relation subset the product of the candidate counts
        # (variant "all": equalities + inequalities + unconstrained of each relation), else one
        n_ip_py = sum(math.prod(len(jg.vertices[al].equalities) + len(jg.vertices[al].inequalities) + 1
                                for al in aliases) if self.variant == "all" else 1 for _, aliases, _ in dots)
        ne.apply_ids(jg)
        corr_us, corr_db_us, corr, corr_db = math.inf, math.inf, {}, {}
        for _ in range(max(1, n_best)):
            c0 = time.perf_counter()
            corr = self.corr_index.fetch(jg)                              # in-memory corr_norms index
            c1 = time.perf_counter()
            corr_db = self.fetch_corr_norms(self.corr_con, jg, ne.p_max)  # DuckDB (as the Python path)
            c2 = time.perf_counter()
            corr_us = min(corr_us, (c1 - c0) * 1e6)
            corr_db_us = min(corr_db_us, (c2 - c1) * 1e6)
        l0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):   # the Berge solver prints its constraints
            est, _ = self.run_solver(jg, statistics, dots, corr, method="berge", demo_mode=False, verbose=False)
        l1 = time.perf_counter()
        return {"corr_us": corr_us,
                "corr_duckdb_us": corr_db_us, "corr_index_equal": int(corr == corr_db),
                "n_corr": len(corr), "n_dots": len(dot_stats), "n_stats": len(statistics), "n_ip_python": n_ip_py,
                "py_parse_for_lp_us": (p1 - p0) * 1e6, "glop_lp_us_native": (l1 - l0) * 1e6,
                "estimate_native": float(est)}

    def paper(self, sql: str) -> dict:
        """The Python path, best-of-py_reps per component (fresh JoinGraph per rep)."""
        from corrbound.native import to_estimation_sql
        best = {"py_parse_us": math.inf, "py_fetch_us": math.inf, "py_gip_us": math.inf,
                "py_gip_paper_metric_us": math.inf, "py_corr_us": math.inf}
        for _ in range(self.py_reps):
            t0 = time.perf_counter()
            jg = self.parse_py(to_estimation_sql(sql), self.py_schema)
            t1 = time.perf_counter()
            st = self.fetch_statistics_for_query(self.config, self.dbm, jg)
            t2 = time.perf_counter()
            dots, _, gip_s = self.tensor.fetch_tensor_estimates(jg, debug_timing=False)
            t3 = time.perf_counter()
            corr = self.fetch_corr_norms(self.py_con, jg, self.config.p_max)
            t4 = time.perf_counter()
            for k, v in (("py_parse_us", t1 - t0), ("py_fetch_us", t2 - t1), ("py_gip_us", t3 - t2),
                         ("py_gip_paper_metric_us", gip_s), ("py_corr_us", t4 - t3)):
                best[k] = min(best[k], v * 1e6)
        l0 = time.perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            est, _ = self.run_solver(jg, st, dots, corr, method="berge", demo_mode=False, verbose=False)
        best["py_glop_lp_us"] = (time.perf_counter() - l0) * 1e6
        best["estimate_python"] = float(est)
        return best


def paper_estimates(results_dir: Path, bench: str, R: str) -> tuple[dict, str | None]:
    for base in (results_dir, REPO / "results/reproduced", REPO / "results/paper"):
        p = base / "accuracy_acyclic" / bench / f"corrbound_d_{bench}_R{R}.csv"
        if p.exists():
            with open(p) as f:
                return {int(r["QueryID"]): float(r["corrbound_Estimate"]) for r in csv.DictReader(f)}, \
                    str(p.relative_to(REPO)) if p.is_relative_to(REPO) else str(p)
    return {}, None


def fmt_us(x):
    return "-" if x is None else (f"{x/1000:.3f} ms" if x >= 1000 else f"{x:.1f} us")


# ----------------------------------------------------------------------------- modes
def single_query(a, R: str) -> int:
    m = Measurer(a.benchmark, R, a.threads, py_reps=a.py_reps, tensor_dir=a.tensor_dir, variant=a.tensor_variant)
    sql = a.sql.strip()
    r = m.native(sql, a.n_best)
    log(f"\nbenchmark {a.benchmark}  R={R}  OpenMP threads {m.native_threads}  best-of-{a.n_best}  "
        f"load avg {os.getloadavg()[0]:.1f}")
    log(f"estimate (optimized native path): {r['estimate_native']:.6g}")
    log("optimized path timing (per query):")
    log(f"  parse  (native)              {fmt_us(r['parse_us'])}")
    log(f"  fetch  (native stats + ids)  {fmt_us(r['fetch_us'])}")
    log(f"  GIP    (native 2-way+k-way)  {fmt_us(r['gip_us'])}   ({r['n_dots']} relation subsets, "
        f"{r['n_ip_2way'] + r['n_ip_kway']} inner products, tensor variant {m.variant})")
    log(f"  corr   (in-memory index)     {fmt_us(r['corr_us'])}   ({r['n_corr']} corr-norm entries; "
        f"DuckDB fetch: {fmt_us(r['corr_duckdb_us'])}, equal: {bool(r['corr_index_equal'])})")
    log(f"  = native call from Python    {fmt_us(r['native_call_us'])} (+ corr {fmt_us(r['corr_us'])})")
    log(f"  LP     (Python GLOP, 1 LP)   {fmt_us(r['glop_lp_us_native'])}   "
        "(the C++ HiGHS all-subqueries time is measured by the benchmark mode)")
    # known query? -> show its C++ LP time from a previous benchmark run
    qfile = REPO / "benchmarks/workloads" / a.benchmark / f"{a.benchmark}Queries.sql"
    qs = [q.strip() for q in qfile.read_text().splitlines() if q.strip()]
    if sql in qs:
        qid = qs.index(sql) + 1
        lp, src, looked = None, None, []
        # the results dir of this call, then the defaults of the benchmark mode (full run, --quick run)
        for rd in dict.fromkeys([Path(a.results_dir), REPO / "results/reproduced", REPO / "results/quick"]):
            pq = rd / "estimation_time_optimized" / a.benchmark / "per_query.csv"
            looked.append(os.path.relpath(pq, REPO))
            if lp is None and pq.exists():
                with open(pq) as f:
                    for row in csv.DictReader(f):
                        if int(row["QueryID"]) == qid and row["lp_ms_parallel"] not in ("", "nan"):
                            lp, src = float(row["lp_ms_parallel"]), os.path.relpath(pq, REPO)
        log(f"  (workload query {qid}; C++ HiGHS LP, all subqueries in parallel: "
            + (f"{lp:.3f} ms, from {src})" if lp is not None else
               f"n/a - not in {', '.join(looked)}; run the benchmark mode for this query first)"))
    if a.py_reps > 0:
        p = m.paper(sql)
        log(f"Python path (sqlparse + DuckDB), best-of-{a.py_reps}:")
        log(f"  parse {fmt_us(p['py_parse_us'])}  fetch {fmt_us(p['py_fetch_us'])}  "
            f"GIP {fmt_us(p['py_gip_paper_metric_us'])}  corr {fmt_us(p['py_corr_us'])}  "
            f"LP (GLOP) {fmt_us(p['py_glop_lp_us'])}")
        log(f"  estimate {p['estimate_python']:.6g}   rel diff native vs Python path "
            f"{rel(r['estimate_native'], p['estimate_python']):.2e}")
    return 0


def benchmark_run(a, R: str, prov: dict) -> int:
    bench = a.benchmark
    out_dir = Path(a.results_dir) / "estimation_time_optimized" / bench
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if R == DEFAULT_R[bench] else f"_R{R}"
    qfile = REPO / "benchmarks/workloads" / bench / f"{bench}Queries.sql"
    queries = [q for q in qfile.read_text().splitlines() if q.strip()]
    qids = parse_ids(a.queries, len(queries))
    if a.quick and not a.queries:
        qids = qids[:10]
    old_summary = out_dir / f"summary{suffix}.json"
    if old_summary.exists() and not a.force:
        try:
            n_old = int(json.loads(old_summary.read_text()).get("n_queries_measured")
                        or json.loads(old_summary.read_text()).get("n_queries") or 0)
        except (OSError, ValueError, TypeError):
            n_old = 0
        # only a run over the whole workload is protected; partial runs (--quick, --queries) replace each other
        if n_old >= len(queries) > len(qids):
            log(f"[run] refusing to overwrite {os.path.relpath(old_summary, REPO)} (a run over all {n_old} queries) with "
                f"a {len(qids)}-query run: pass another --results-dir or --force")
            return 2
    load_before = load_info()
    log(f"[run] {bench} R={R}: {len(qids)} queries, native best-of-{a.n_best}, Python path best-of-{a.py_reps}, "
        f"threads {a.threads}; load {load_before['loadavg_1_5_15']}")

    # ---- LP JSON availability (optionally wait for the exporter) ----
    lp_root = Path(a.lp_json_dir) if a.lp_json_dir else REPO / "output/lp_json" / bench / f"corrbound_d_R{R}"
    if not a.lp_json_dir and not a.no_lp and not lp_dir_status(lp_root, bench, qids)["complete"]:
        quick_root = lp_root.with_name(lp_root.name + "_quick")      # export_lps.py --quick (first 3 queries)
        if lp_dir_status(quick_root, bench, qids)["complete"]:
            log(f"[lp] no LP JSONs in {lp_root.relative_to(REPO)}; using {quick_root.relative_to(REPO)} (export_lps.py --quick)")
            lp_root = quick_root
    if not a.no_lp and a.lp_wait_min > 0:
        deadline = time.time() + a.lp_wait_min * 60
        while time.time() < deadline and len(lp_dir_status(lp_root, bench, qids)["complete"]) < len(qids):
            time.sleep(60)

    m = Measurer(bench, R, a.threads, py_reps=a.py_reps, tensor_dir=a.tensor_dir, variant=a.tensor_variant)
    log(f"[run] tensor variant {m.variant}; native load {m.t_native_load:.2f}s (OpenMP threads {m.native_threads}); "
        f"Python path load {m.t_py_load if m.t_py_load is None else round(m.t_py_load, 2)}s")
    # Three passes over the queries, so that the native timing loop is not interleaved with DuckDB /
    # Python work (idle gaps between OpenMP regions make the kernel threads sleep; waking them on a
    # loaded machine costs up to ms): 1) native parse/fetch/GIP timing, 2) native estimate + corr
    # norms, 3) Python path. Each pass measures every query best-of-N back to back.
    rows = [{"QueryID": q} for q in qids]
    passes = [("native timing", lambda sql: m.native_timing(sql, a.n_best)),
              ("native estimate + corr norms", lambda sql: m.native_estimate(sql, a.n_best))]
    if a.py_reps > 0:
        passes.append(("Python path", m.paper))
    load_pass = {}
    for name, fn in passes:
        t_run = time.perf_counter()
        for r in rows:
            r.update(fn(queries[r["QueryID"] - 1]))
        load_pass[name] = load_info()
        log(f"[run] pass '{name}': {len(rows)} queries in {time.perf_counter() - t_run:.1f}s; "
            f"load {load_pass[name]['loadavg_1_5_15']}")

    # ---- LP (C++ HiGHS, all subqueries in parallel) ----
    lp = {"status": "pending", "json_dir": str(lp_root)}
    lp_ms: dict[int, float] = {}
    if not a.no_lp:
        st = lp_dir_status(lp_root, bench, qids)
        if st["complete"]:
            res = run_lp_runner(lp_root, bench, qids, out_dir / f"lp_corrbound_d_{bench}{suffix}_parallel.csv",
                                a.lp_runs, a.threads, a.lp_invocations)
            lp_ms = res["ms"]
            lp.update(status="ok" if len(lp_ms) == len(qids) else "partial", highs=res["highs"],
                      runner_wall_s=round(res["wall_s"], 1), n_queries=len(lp_ms), n_lps=st["n_lps"],
                      runs_per_query=a.lp_runs, invocations=a.lp_invocations, omp_threads=a.threads,
                      mean_of_median_per_invocation_ms=[round(pystats.fmean(x[i] for x in res["median_per_invocation_ms"].values()
                                                                            if len(x) > i), 4)
                                                        for i in range(a.lp_invocations)],
                      missing_queries=[q for q in qids if q not in lp_ms],
                      csv=str((out_dir / f"lp_corrbound_d_{bench}{suffix}_parallel.csv")))
        else:
            lp["note"] = (f"no complete LP JSONs for these queries under {st['dir']} (nor in its _quick sibling): run "
                          f"scripts/export_lps.py --benchmark {bench} --variant corrbound_d [--quick], or pass --lp-json-dir")
            log(f"[lp] pending: {lp['note']}")
    load_after = load_info()
    snaps = [load_before, load_after] + list(load_pass.values())
    peak = max(x["loadavg_1_5_15"][0] for x in snaps)
    saturated = peak >= 0.85 * (os.cpu_count() or 1)
    if saturated:
        log(f"[warn] 1-min load average reached {peak:.0f} on {os.cpu_count()} hardware threads: the machine was "
            "saturated; observed effect on this box: every C++ LP query then takes ~12 ms (vs ~0.2-1 ms) and the "
            "native GIP inflates too. Re-run when the machine is less loaded.")

    # ---- estimates vs Python-path CSV ----
    est_paper, est_src = paper_estimates(Path(a.results_dir), bench, R)
    est_note = None
    if est_src and est_src.startswith("results/paper/"):
        est_note = "no reproduced accuracy CSV found: compared with the paper's result file"
    for r in rows:
        q = r["QueryID"]
        r["lp_ms_parallel"] = lp_ms.get(q, float("nan"))
        pre = (r["native_total_us"] + r["corr_us"]) / 1000      # best nt_fetch call (parse+fetch+GIP) + corr
        r["total_ms"] = pre + r["lp_ms_parallel"] if q in lp_ms else float("nan")
        r["estimate_paper"] = est_paper.get(q, float("nan"))
        r["rel_diff"] = rel(r["estimate_native"], est_paper[q]) if q in est_paper else float("nan")
        if "estimate_python" in r:
            r["rel_diff_python"] = rel(r["estimate_native"], r["estimate_python"])
            r["py_total_ms"] = ((r["py_parse_us"] + r["py_fetch_us"] + r["py_gip_paper_metric_us"] + r["py_corr_us"])
                                / 1000 + r["lp_ms_parallel"]) if q in lp_ms else float("nan")

    cols = ["QueryID", "parse_us", "fetch_us", "gip_us", "corr_us", "lp_ms_parallel", "estimate_native",
            "estimate_paper", "rel_diff", "total_ms", "native_total_us", "native_call_us", "corr_duckdb_us",
            "corr_index_equal", "n_dots", "n_ip_2way", "n_ip_kway", "n_ip_python", "n_candidates", "n_corr",
            "estimate_python", "rel_diff_python", "py_parse_us", "py_fetch_us", "py_gip_us", "py_gip_paper_metric_us",
            "py_corr_us", "py_glop_lp_us", "py_total_ms", "glop_lp_us_native", "py_parse_for_lp_us"]
    cols = [c for c in cols if c in rows[0]]
    pq = out_dir / f"per_query{suffix}.csv"
    with open(pq, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: (repr(r[c]) if isinstance(r[c], float) else r[c]) for c in cols})

    # the summary means cover the same queries in every column: with LPs for only some queries (e.g. the
    # 3-query LP export of --quick), only those; per_query.csv keeps all measured queries
    all_rows = rows
    if lp_ms and len(lp_ms) < len(rows):
        rows = [r for r in rows if r["QueryID"] in lp_ms]
        log(f"[summary] LP JSONs for {len(rows)} of {len(all_rows)} queries: summary.json covers those {len(rows)} "
            "queries only (per_query.csv has all)")

    def S(key, scale=1.0):
        s = stat([r[key] * scale for r in rows if key in r])
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in s.items()}

    lp_list = [r["lp_ms_parallel"] for r in rows]
    native = {"parse_ms": S("parse_us", 1e-3), "fetch_ms": S("fetch_us", 1e-3), "gip_ms": S("gip_us", 1e-3),
              "corr_ms": S("corr_us", 1e-3), "corr_duckdb_ms": S("corr_duckdb_us", 1e-3),
              "corr_index_equal_to_duckdb": f"{sum(r['corr_index_equal'] for r in rows)}/{len(rows)}",
              "parse_fetch_gip_ms": S("native_total_us", 1e-3),
              "native_call_from_python_ms": S("native_call_us", 1e-3),
              "lp_ms_parallel": {k: (round(v, 6) if isinstance(v, float) else v) for k, v in stat(lp_list).items()},
              "total_ms": S("total_ms"),
              "python_joingraph_parse_for_lp_ms": S("py_parse_for_lp_us", 1e-3),
              "python_glop_lp_full_query_ms": S("glop_lp_us_native", 1e-3)}
    summary = {
        "benchmark": bench, "R": R, "n_queries": len(rows), "n_queries_measured": len(all_rows),
        "query_ids": ",".join(str(r["QueryID"]) for r in rows) if len(rows) < len(all_rows) else
        (f"{qids[0]}..{qids[-1]}" if qids else ""),
        "quick": bool(a.quick),
        "tensor_variant": m.variant,
        "inner_products": {
            "relation_subsets_total": sum(r["n_dots"] for r in all_rows),
            "native_2way_total": sum(r["n_ip_2way"] for r in all_rows),
            "native_kway_total": sum(r["n_ip_kway"] for r in all_rows),
            "python_total": sum(r["n_ip_python"] for r in all_rows),
            "note": "per query: relation subsets = DotProdStats entries; native = 2-way SVD dots and k>=3 products "
                    "computed (candidate combinations, duplicate candidates merged); python = candidate combinations "
                    "the Python path evaluates"},
        "method": {
            "native": f"libcorrnative.so nt_fetch, best-of-{a.n_best} per query and per phase (C CLOCK_MONOTONIC timers); "
                      "corr norms (corr_ms): in-memory CorrNormIndex (corrbound.native.corr_index, Python dicts), "
                      "checked equal to the DuckDB fetch_corr_norms (corr_duckdb_ms) on every query; best-of-N",
            "paper_path": "paper_path_measured = Python implementation wall time including Python overhead: "
                          f"Python sqlparse parse, DuckDB fetch_statistics_for_query, CompressedTensor.fetch_tensor_estimates "
                          f"(gip_ms = its dot_product_estimation_time timer), fetch_corr_norms; best-of-{a.py_reps} "
                          "per query and step, in a pass right after the native passes (same process, same load)",
            "lp": "C++ HiGHS corrbound_parallel --parallel --warmup-pass: per query, wall time to build+solve all its "
                  f"subquery LPs in parallel; median over {a.lp_runs} runs per invocation, min over {a.lp_invocations} "
                  "invocations; the same LPs (exported from the Python path) serve both paths",
            "total_ms": "per query: optimized = best nt_fetch call (parse+fetch+GIP) + corr + LP(parallel); Python path = "
                        "parse + fetch + GIP + corr + LP(parallel); then mean/median over queries. The "
                        "optimized total is a sum of separately timed parts: it excludes the Python JoinGraph parse that the "
                        "corr-norm lookup and the LP construction still need (python_joingraph_parse_for_lp_ms) and the LP "
                        "construction in Python (the timed LPs are the exported JSONs of the Python path); a "
                        "NativeEstimator.estimate() call from Python, which includes these steps, takes several ms",
        },
        "threads": {"native_omp": m.native_threads, "lp_omp": a.threads, "choice": a.threads_mode,
                    "OPENBLAS_NUM_THREADS": "1"},
        "machine": {"cpu": platform.processor() or platform.machine(), "nproc": os.cpu_count(), "host": platform.node()},
        "load": {"before": load_before, "after_passes": load_pass, "after_lp": load_after,
                 "peak_load1": peak, "saturated": saturated,
                 "note": "shared machine; timings are best-of-N per query, means are sensitive to load, medians are stable"},
        "lp": lp,
        "inputs": prov,
        "optimized_native": native,
        "estimates": {
            "estimate_paper_source": est_src,
            "estimate_paper_note": est_note,
            "max_rel_diff_vs_estimate_paper": max((r["rel_diff"] for r in all_rows if not math.isnan(r["rel_diff"])),
                                                  default=None),
            "n_rel_diff_gt_1e-6_vs_estimate_paper": sum(1 for r in all_rows if not math.isnan(r["rel_diff"])
                                                         and r["rel_diff"] > 1e-6),
        },
        "load_seconds": {"native_blobs_and_corr_index": round(m.t_native_load, 3),
                         "corr_index": round(m.t_corr_index_load, 3), "corr_index_rows": m.corr_index.n_rows,
                         "python_pickles": None if m.t_py_load is None else round(m.t_py_load, 3)},
    }
    if a.py_reps > 0:
        summary["paper_path_measured"] = {
            "parse_ms": S("py_parse_us", 1e-3), "fetch_ms": S("py_fetch_us", 1e-3),
            "gip_ms": S("py_gip_paper_metric_us", 1e-3), "gip_wall_ms": S("py_gip_us", 1e-3),
            "corr_ms": S("py_corr_us", 1e-3), "glop_lp_ms_full_query_only": S("py_glop_lp_us", 1e-3),
            "lp_ms_parallel": native["lp_ms_parallel"], "total_ms": S("py_total_ms")}
        diffs = [r["rel_diff_python"] for r in all_rows]   # estimates: every measured query
        summary["estimates"].update({
            "max_rel_diff_vs_paper_path_same_run": max(diffs),
            "n_rel_diff_gt_1e-6_vs_paper_path_same_run": sum(d > 1e-6 for d in diffs),
            "n_identical_vs_paper_path_same_run": sum(d == 0.0 for d in diffs)})
        sp = {}
        pm, nm = summary["paper_path_measured"], native
        for k_py, k_nat in (("parse_ms", "parse_ms"), ("fetch_ms", "fetch_ms"), ("gip_ms", "gip_ms"),
                            ("corr_ms", "corr_ms"), ("total_ms", "total_ms")):
            a_, b_ = pm[k_py]["mean"], nm[k_nat]["mean"]
            sp[k_py] = round(a_ / b_, 2) if a_ and b_ else None
        summary["speedup_mean_paper_over_native"] = sp
    else:
        pj = out_dir / f"parity_{bench}_R{R}.json"
        summary["paper_path_measured"] = {"note": f"not measured (--py-reps 0); see {pj.name}" if pj.exists() else
                                          "not measured (--py-reps 0)"}
    try:
        pn = json.load(open(REPO / "results/paper/paper_numbers.json"))["table1_estimation_time_ms"]["corrbound_d"][bench]
        summary["paper_reported_table1_ms"] = pn
    except Exception:  # noqa: BLE001
        pass
    with open(out_dir / f"summary{suffix}.json", "w") as f:
        json.dump(summary, f, indent=1)
    log(f"[out] {pq}\n[out] {out_dir / f'summary{suffix}.json'}")
    nm = native
    log(f"[summary] native mean ms: parse {nm['parse_ms']['mean']:.4f} fetch {nm['fetch_ms']['mean']:.4f} "
        f"GIP {nm['gip_ms']['mean']:.4f} corr {nm['corr_ms']['mean']:.4f} LP {nm['lp_ms_parallel']['mean']} "
        f"total {nm['total_ms']['mean']}")
    if a.py_reps > 0:
        pm = summary["paper_path_measured"]
        log(f"[summary] Python-path mean ms: parse {pm['parse_ms']['mean']:.3f} fetch {pm['fetch_ms']['mean']:.3f} "
            f"GIP {pm['gip_ms']['mean']:.3f} corr {pm['corr_ms']['mean']:.3f} total {pm['total_ms']['mean']}")
        log(f"[summary] estimates: max rel diff native vs Python path (same run) "
            f"{summary['estimates']['max_rel_diff_vs_paper_path_same_run']:.3g}")
    if est_src:
        log(f"[summary] estimates vs {est_src}: max rel diff "
            f"{summary['estimates']['max_rel_diff_vs_estimate_paper']}, "
            f"{summary['estimates']['n_rel_diff_gt_1e-6_vs_estimate_paper']} queries > 1e-6"
            + (f"\n[summary]   note: {est_note}" if est_note else ""))
    return 0


def main() -> int:
    a = A
    R = str(a.R or DEFAULT_R[a.benchmark])
    prov = ensure_native(a.benchmark, R, a.no_build, a.tensor_dir)
    if a.sql:
        return single_query(a, R)
    return benchmark_run(a, R, prov)


if __name__ == "__main__":
    sys.exit(main())
