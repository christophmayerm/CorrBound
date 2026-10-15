# pyright: reportMissingTypeStubs=false
"""CorrBound-s: CorrBound with Fast-AMS sketches of the degree vectors (paper Sec. 4, Sec. 7.6).

Two modes:

  --mode sketch (default; Fig 1, Table 1 GIP part, Table 2)
      1. builds the sketch statistics with corrbound.sketches.sketch_stats_generator.generate_sketch_stats
         (3 families of rows x cols Fast-AMS sketch matrices per (relation, join column), one per
         MCV / histogram bucket; pickled to output/sketches/<bench>_hash_{1,2,1_2}_joins.pkl), timed;
      2. estimates all 70 JOBlight / 146 STATS queries with CorrBound (LP, OR-Tools GLOP) using the
         sketch-estimated 2-way and 3-way inner products.
      Writes (under --results-dir, default results/reproduced):
        precompute/<bench>/sketch_time_r<rows>_c<cols>.json    key sketch_hash_sketches_generation (s) = Table 2 time
        precompute/<bench>/sketch_sizes_r<rows>_c<cols>.json   key sketch_size (MB = 2^20 bytes) = Table 2 space
        accuracy_acyclic/<bench>/corrbound_s_<bench>_r<rows>_c<cols>.csv        QueryID, corrbound_Estimate
        accuracy_acyclic/<bench>/gip_time_corrbound_s_<bench>_r<rows>_c<cols>.json
            {"per_query_seconds": [...], "mean_ms": ..., "implementation", "n_best", "threads", "load_avg", ...}:
            Table 1 "a" part, the paper's method: per query, the sum of the time.time() timers around the sketch
            inner products of all its 2-/3-way joins (matrix lookup + torch arithmetic), one call per query (the
            first estimate of the query). Also kept: the best of --repeats calls (python_torch_best_of_repeats) and
            the kernel-only time of a NumPy batch kernel (numpy_kernel: the matrices looked up first, untimed; the
            arithmetic of all joins in one call, single thread, best of --kernel-n-best warm calls; every result
            checked to equal the torch estimate).
      Paper settings: 5 x 4096 (JOBlight), 5 x 512 (STATS). Needs torch + kwisehash
      (scripts/setup_sketches.sh). The sketches are randomized (hash seeds from torch's RNG), so per-query
      estimates depend on the seed; --seed fixes the seed of a run.

  --mode prefiltered (Fig 3, "default setting of UCISketch", paper Sec. 7.6)
      The selection predicates are applied in a preprocessing step and the sketches are built on the
      pre-filtered relations. CorrBound-s then takes the 2-/3-way join-size estimates of those
      sketches (5 x <bins> count sketches, computed by the UCISketch code on the filtered inputs; shipped
      per sub-query in output/uci_sketches_precomputed/<b>_sub_bin_<bins>_medians_5.csv) as inner-product
      statistics; all other statistics (lp-norms) are as before. This is the paper's
      `uci_sketch_enabled=True, uci_sketch_num_tables=3` configuration (result dirs
      lpbound_with_uci_sketch_bin_<bins>). No torch needed. Writes
        sketch_prefiltered/<bench>/corrbound_s_<bench>_r5_c<bins>.csv   QueryID, corrbound_Estimate
        sketch_prefiltered/<bench>/ucisketch_<bench>_r5_c<bins>.csv     QueryID, ucisketch_Estimate, estimation_time_ms
            (UCISketch's own full-query estimates, re-collected from <b>_bin_<bins>_medians_5.csv;
             UCISketch itself is third-party and not re-run)

Examples (from the repo root):
  .venv/bin/python benchmarks/experiments/accuracy_acyclic.py --benchmark stats --rows 5 --cols 512
  .venv/bin/python benchmarks/experiments/accuracy_acyclic.py --benchmark joblight --rows 5 --cols 4096
  .venv/bin/python benchmarks/experiments/accuracy_acyclic.py --mode prefiltered --benchmark stats --bins 10000
  .venv/bin/python benchmarks/experiments/accuracy_acyclic.py --benchmark stats --quick
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

# repo root / src on sys.path (works as a script and as `python -m benchmarks.experiments.accuracy_acyclic`)
project_root = Path(__file__).resolve().parent.parent.parent
for _p in (project_root, project_root / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

DEFAULT_COLS = {"joblight": 4096, "stats": 512}  # paper: CorrBound-s 5x4096 (JOBlight), 5x512 (STATS)
N_QUERIES = {"joblight": 70, "stats": 146}
QUICK_N = 10
UCI_PREFIX = {"joblight": "job_light", "stats": "stats"}


def _set_env(benchmark: str, mode: str, threads: int | None) -> None:
    """Must run before any corrbound module is imported (module-level mode switches)."""
    os.environ["CORRBOUND_MODE"] = "sketches" if mode == "sketch" else "uci_sketch"
    os.environ["BENCHMARK"] = benchmark
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if threads:
        os.environ["OMP_NUM_THREADS"] = str(threads)
        os.environ["MKL_NUM_THREADS"] = str(threads)


def _quiet(verbose: bool):
    """The LP solver prints the whole LP per query; hide it unless --verbose."""
    return contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())


def _loadavg() -> list[float]:
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return []


def _read_queries(benchmark: str) -> list[str]:
    from corrbound.config.paths import CorrBoundPaths

    with open(f"{CorrBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql", "r") as f:
        return [q for q in f.read().splitlines() if q.strip()]


def _query_ids(args, n_total: int) -> list[int]:
    if args.queries:
        return [int(q) for q in args.queries.split(",")]
    return list(range(1, (QUICK_N if args.quick else n_total) + 1))


def _results_root(results_dir: str) -> Path:
    p = Path(results_dir)
    return p if p.is_absolute() else project_root / p


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)
    print(f"[accuracy_acyclic] wrote {path.relative_to(project_root) if path.is_relative_to(project_root) else path}")


def _check_sketch_deps() -> None:
    try:
        import torch  # noqa: F401
        import kwisehash  # noqa: F401
    except ImportError as e:
        sys.exit(
            f"[accuracy_acyclic] CorrBound-s needs torch and kwisehash ({e}).\n"
            "  Install them with: scripts/setup_sketches.sh   (see README.md)"
        )


def _ensure_statistics(benchmark: str) -> float | None:
    """The sketches are built per MCV / histogram bucket of the lp-norm statistics, so the DuckDB DB
    needs the norms and *_mcv / *_histogram tables. Build them (paper config) if missing.
    Returns the build time in seconds, or None if nothing had to be built."""
    import duckdb
    from corrbound.config.benchmark_schema import load_benchmark_schema
    from corrbound.config.corrbound_config import CorrBoundConfig
    from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager

    config = CorrBoundConfig(benchmark_name=benchmark)
    dbm = DatabaseManager(load_benchmark_schema(config))
    if not os.path.exists(dbm.duckdb_file):
        sys.exit(f"[accuracy_acyclic] {dbm.duckdb_file} missing: run scripts/setup_data.sh first")
    con = duckdb.connect(dbm.duckdb_file, read_only=True)
    tables = {t[0].lower() for t in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    con.close()
    if "norms" in tables and any(t.endswith("_mcv") for t in tables):
        return None
    print(f"[accuracy_acyclic] {benchmark}: lp-norm statistics missing in the DB -> building them (paper config)")
    from corrbound.acyclic.corrbound import build_corrbound_statistics

    t0 = time.perf_counter()
    build_corrbound_statistics(
        CorrBoundConfig(benchmark_name=benchmark, tensor_enabled=True, join_corr_norms_enabled=True),
        recompute_corrbound_statistics=True,
    )
    return time.perf_counter() - t0


def _sketch_files(benchmark: str) -> list[Path]:
    from corrbound.config.paths import CorrBoundPaths

    return [Path(CorrBoundPaths.SKETCHES_DIR) / f"{benchmark}_hash_{h}_joins.pkl" for h in ("1", "2", "1_2")]


def _sketch_kernel_inputs(cb, join_graph):
    """The sketch matrices of every 2-/3-way join of the query, looked up as TwoWayJoinSketch._estimate_join_size and
    ThreeWayJoinSketch.estimate_join_size do (untimed), as dense int32 arrays of shape
    (joins, hash families, relations, rows, cols), plus the (join_pool_id, aliases) keys of the joins."""
    import numpy as np
    import torch

    from corrbound.acyclic.join_graph.join_graph_utils import get_subqueries_w_n_tables

    tw, th = cb.two_way_join_sketch, cb.three_way_join_sketch
    families = {2: [(tw.hash_1_sketches, tw.hash_1_sketches), (tw.hash_2_sketches, tw.hash_2_sketches)],
                3: [(th.hash_1_sketches, th.hash_1_2_sketches, th.hash_2_sketches),
                    (th.hash_2_sketches, th.hash_1_sketches, th.hash_1_2_sketches),
                    (th.hash_1_2_sketches, th.hash_1_sketches, th.hash_2_sketches)]}

    def dense(m):
        m = m.to_dense() if m.is_sparse else m
        return m.to(torch.int32).numpy()

    out = {}
    for n, fams in families.items():
        keys, mats = [], []
        for pool_id, pairs in get_subqueries_w_n_tables(join_graph, n, False):
            vs = [join_graph.vertices[a] for a, _ in pairs]
            mats.append([[dense(fam[i][(v.relation_name, c)].get_sketch_matrix_by_predicates(v))
                          for i, (v, (_a, c)) in enumerate(zip(vs, pairs))] for fam in fams])
            keys.append((pool_id, tuple(a for a, _ in pairs)))
        out[n] = (keys, np.ascontiguousarray(np.asarray(mats, dtype=np.int32)) if mats else None)
    return out


def _sketch_kernel(inputs):
    """The sketch inner products of all joins of a query: per join and hash family, the elementwise product of the
    relations' matrices (int32 arithmetic modulo 2**32, as in torch), summed over the bins per row (int64, like torch.sum), then the
    lower median over the rows of all families (torch.median). Returns {n: int64 array of estimates}."""
    import numpy as np

    res = {}
    for n, (_keys, M) in inputs.items():
        if M is None:
            continue
        P = M[:, :, 0] * M[:, :, 1]
        for i in range(2, n):
            np.multiply(P, M[:, :, i], out=P)
        S = np.add.reduce(P, axis=-1, dtype=np.int64).reshape(M.shape[0], -1)
        S.sort(axis=1)
        res[n] = S[:, (S.shape[1] - 1) // 2]
    return res


def _time_sketch_kernel(inputs, n_best: int) -> tuple[float, dict]:
    """(fastest of n_best timed kernel calls after one warm-up call, the kernel's estimates)."""
    res = _sketch_kernel(inputs)
    pc, best = time.perf_counter, float("inf")
    for _ in range(max(1, n_best)):
        t0 = pc()
        _sketch_kernel(inputs)
        best = min(best, pc() - t0)
    return best, res


class _BestOf:
    """Wraps TwoWayJoinSketch/ThreeWayJoinSketch.compute_*_estimate: runs it n times on the same join
    graph and returns the fastest run (the estimates are deterministic for fixed sketches). The
    per-call times (ms) of the first run are kept in self.first_ms for reporting."""

    def __init__(self, fn, n: int):
        self.fn, self.n = fn, max(1, n)
        self.first_ms: list[float] = []
        self.last = None  # (join_graph, DotProdStats) of the last call, for the kernel-only timing

    def __call__(self, join_graph, compute_true_join_size: bool = False):
        best = None
        for i in range(self.n):
            res = self.fn(join_graph, compute_true_join_size)
            if i == 0:
                self.first_ms.append(res[2])
            elif res[0] != best[0]:
                raise RuntimeError("sketch estimates differ between repeated runs")
            if best is None or res[2] < best[2]:
                best = res
        self.last = (join_graph, best[0])
        return best


def run_sketch_experiment(args) -> None:
    bench, rows = args.benchmark, args.rows
    cols = args.cols or DEFAULT_COLS[bench]
    tag = f"r{rows}_c{cols}"
    root = _results_root(args.results_dir)
    acc_dir, pre_dir = root / "accuracy_acyclic" / bench, root / "precompute" / bench

    _check_sketch_deps()
    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    import pandas as pd

    from corrbound.config.corrbound_config import CorrBoundConfig
    from corrbound.config.paths import CorrBoundPaths

    stats_build_s = _ensure_statistics(bench)

    config = CorrBoundConfig(
        benchmark_name=bench,
        sketch_stats_enabled=True,
        dot_product_enabled=False,
        num_estimates=rows,
        bins=cols,
        result_dir=f"accuracy_acyclic_sketch_{tag}",
    )

    # ---- 1. sketch statistics (precompute) --------------------------------------------------
    meta_file = Path(CorrBoundPaths.SKETCHES_DIR) / f"{bench}_sketch_meta.json"
    meta = {"benchmark": bench, "rows": rows, "cols": cols, "seed": args.seed}
    reuse = False
    if args.reuse_sketches and meta_file.exists() and all(p.exists() for p in _sketch_files(bench)):
        with open(meta_file) as f:
            reuse = json.load(f) == meta
        print(f"[accuracy_acyclic] --reuse-sketches: {'reusing' if reuse else 'cannot reuse (different settings)'} {meta_file}")
    if not reuse:
        from corrbound.sketches.sketch_stats_generator import generate_sketch_stats

        Path(CorrBoundPaths.SKETCHES_DIR).mkdir(parents=True, exist_ok=True)
        if args.seed >= 0:
            torch.manual_seed(args.seed)
        load_before = _loadavg()
        print(f"[accuracy_acyclic] building {bench} sketches {rows}x{cols} (torch threads {torch.get_num_threads()}) ...")
        t0 = time.perf_counter()
        times = generate_sketch_stats(config)
        wall = time.perf_counter() - t0
        print(f"[accuracy_acyclic] sketches built: {times['sketch_hash_sketches_generation']:.2f} s (incl. pickling {wall:.2f} s)")
        with open(meta_file, "w") as f:
            json.dump(meta, f)
        timing = dict(times)
        timing.update(
            {
                "wall_seconds_incl_pickling": wall,
                "benchmark": bench,
                "rows": rows,
                "cols": cols,
                "seed": args.seed,
                "torch_threads": torch.get_num_threads(),
                "loadavg_before": load_before,
                "loadavg_after": _loadavg(),
                "lpnorm_statistics_build_seconds": stats_build_s,
                "note": "sketch_hash_sketches_generation = Table 2 CorrBound-s precompute time (single run on a "
                "shared machine, see loadavg); lp-norm statistics are shared with LpBound and not included",
            }
        )
        _write_json(pre_dir / f"sketch_time_{tag}.json", timing)

    files = {p.name: p.stat().st_size for p in _sketch_files(bench)}
    total = sum(files.values())
    _write_json(
        pre_dir / f"sketch_sizes_{tag}.json",
        {"sketch_size": total / 1024 / 1024, "unit": "MB (2^20 bytes)", "bytes": total, "files": files},
    )

    # ---- 2. estimation ----------------------------------------------------------------------
    from corrbound.acyclic.corrbound import CorrBound

    queries = _read_queries(bench)
    qids = _query_ids(args, len(queries))
    cb = CorrBound(config)
    two = _BestOf(cb.two_way_join_sketch.compute_two_way_join_sketch_estimate, args.repeats)
    three = _BestOf(cb.three_way_join_sketch.compute_three_way_join_sketch_estimate, args.repeats)
    cb.two_way_join_sketch.compute_two_way_join_sketch_estimate = two
    cb.three_way_join_sketch.compute_three_way_join_sketch_estimate = three

    estimates, gip_ms, gip_first_ms, wall_ms, kernel_inputs = [], [], [], [], []
    load_before = _loadavg()
    t_all = time.perf_counter()
    for i, qid in enumerate(qids):
        n2, n3 = len(two.first_ms), len(three.first_ms)
        two.last = three.last = None
        t0 = time.perf_counter()
        with _quiet(args.verbose):
            est, _, ms = cb.estimate(input_query_sql=queries[qid - 1], query_id=qid, verbose=False)
        wall_ms.append((time.perf_counter() - t0) * 1000)
        jg = (two.last or three.last or (None, None))[0]
        torch_stats = (two.last[1] if two.last else []) + (three.last[1] if three.last else [])
        kernel_inputs.append((_sketch_kernel_inputs(cb, jg) if jg is not None else {}, torch_stats))
        estimates.append(est)
        gip_ms.append(ms)
        gip_first_ms.append(sum(two.first_ms[n2:]) + sum(three.first_ms[n3:]))
        if args.verbose or (i + 1) % 10 == 0 or i + 1 == len(qids):
            print(f"[accuracy_acyclic] {bench} {i + 1}/{len(qids)} Q{qid}: est={est:.6g} gip={ms:.3f} ms")
    total_s = time.perf_counter() - t_all

    acc_dir.mkdir(parents=True, exist_ok=True)
    out_csv = acc_dir / f"corrbound_s_{bench}_{tag}.csv"
    pd.DataFrame({"QueryID": qids, "corrbound_Estimate": estimates}).to_csv(out_csv, index=False)
    print(f"[accuracy_acyclic] wrote {out_csv.relative_to(project_root) if out_csv.is_relative_to(project_root) else out_csv}")

    def _mean(x):
        return sum(x) / len(x) if x else float("nan")

    def _median(x):
        s = sorted(x)
        return (s[(len(s) - 1) // 2] + s[len(s) // 2]) / 2 if s else float("nan")

    # ---- 3. kernel-only GIP timing (Table 1): the sketch arithmetic of all 2-/3-way joins of a query ----------
    kernel_s, n_checked, mismatches = [], 0, []
    load_kernel_before = _loadavg()
    for qid, (inputs, torch_stats) in zip(qids, kernel_inputs):
        best, res = _time_sketch_kernel(inputs, args.kernel_n_best)
        kernel_s.append(best)
        ref = {(int(pid), tuple(al)): int(v) for pid, al, v in torch_stats}
        for n, (keys, _M) in inputs.items():
            for key, v in zip(keys, res.get(n, [])):
                n_checked += 1
                if ref.get((int(key[0]), tuple(key[1]))) != int(v):
                    mismatches.append({"QueryID": qid, "join": list(key[1]), "kernel": int(v),
                                       "torch": ref.get((int(key[0]), tuple(key[1])))})
    load_kernel_after = _loadavg()
    if mismatches:
        print(f"[accuracy_acyclic] WARNING: {len(mismatches)} kernel results differ from the torch estimates: {mismatches[:3]}")
    kernel_ms = [x * 1000 for x in kernel_s]
    _write_json(
        acc_dir / f"gip_time_corrbound_s_{bench}_{tag}.json",
        {
            "per_query_seconds": [m / 1000 for m in gip_first_ms],
            "mean_ms": _mean(gip_first_ms),
            "median_ms": _median(gip_first_ms),
            "query_ids": qids,
            "implementation": "Python/torch implementation (corrbound.sketches two_way_joins / three_way_joins), "
            "one call per query (the paper's method)",
            "timed_scope": "per query: sum over its 2-way and 3-way joins of the time.time() timers around each "
            "sketch inner product (lookup of the sketch matrices by predicate + torch arithmetic + median); "
            "excludes parsing, statistics fetching and the LP",
            "n_best": 1,
            "threads": torch.get_num_threads(),
            "load_avg": {"start": load_before, "end": load_kernel_before},
            "python_torch_best_of_repeats": {
                "per_query_seconds": [m / 1000 for m in gip_ms],
                "mean_ms": _mean(gip_ms),
                "median_ms": _median(gip_ms),
                "repeats": args.repeats,
            },
            "numpy_kernel": {
                "per_query_seconds": kernel_s,
                "mean_ms": _mean(kernel_ms),
                "median_ms": _median(kernel_ms),
                "implementation": "NumPy batch kernel (benchmarks/experiments/accuracy_acyclic.py _sketch_kernel), "
                "single thread",
                "timed_scope": "per query: the elementwise products, per-row sums and medians of the sketch matrices "
                "of all its 2-way and 3-way joins in one call; excludes the lookup of the matrices by predicate, "
                "parsing, statistics fetching and the LP",
                "n_best": args.kernel_n_best,
                "warmup": 1,
                "threads": 1,
                "load_avg": {"start": load_kernel_before, "end": load_kernel_after},
                "parity": {"n_joins_checked": n_checked, "n_differ_from_torch": len(mismatches), "ok": not mismatches,
                           "examples": mismatches[:5]},
            },
            "mean_estimate_wall_ms_incl_lp": _mean(wall_ms),
            "estimation_total_seconds": total_s,
            "loadavg_before": load_before,
            "loadavg_after": _loadavg(),
            "sketch": {"rows": rows, "cols": cols, "seed": args.seed},
        },
    )
    print(f"[accuracy_acyclic] {bench} GIP (Python/torch, one call per query): mean {_mean(gip_first_ms):.3f} ms; "
          f"NumPy kernel (best of {args.kernel_n_best}): {_mean(kernel_ms):.4f} ms; {n_checked} joins checked, "
          f"{len(mismatches)} differ")


def run_prefiltered_experiment(args) -> None:
    import pandas as pd

    from corrbound.acyclic.corrbound import CorrBound
    from corrbound.config.corrbound_config import CorrBoundConfig
    from corrbound.config.paths import CorrBoundPaths

    bench = args.benchmark
    if args.rows != 5:
        sys.exit("[accuracy_acyclic] --mode prefiltered: only 5-row sketches (medians of 5) are available")
    out_dir = _results_root(args.results_dir) / "sketch_prefiltered" / bench
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = _read_queries(bench)
    qids = _query_ids(args, len(queries))

    for bins in args.bins:
        src_sub = Path(CorrBoundPaths.OUTPUT_DIR) / "uci_sketches_precomputed" / f"{UCI_PREFIX[bench]}_sub_bin_{bins}_medians_5.csv"
        src_full = Path(CorrBoundPaths.OUTPUT_DIR) / "uci_sketches_precomputed" / f"{UCI_PREFIX[bench]}_bin_{bins}_medians_5.csv"
        if not src_sub.exists():
            sys.exit(f"[accuracy_acyclic] {src_sub} missing (run scripts/setup_data.sh, it copies the UCISketch CSVs)")

        config = CorrBoundConfig(
            benchmark_name=bench,
            sketch_stats_enabled=False,
            dot_product_enabled=False,
            uci_sketch_enabled=True,
            uci_sketch_bin_number=bins,
            uci_sketch_num_tables=3,
            result_dir=f"corrbound_with_uci_sketch_bin_{bins}",
        )
        cb = CorrBound(config)
        estimates = []
        t0 = time.perf_counter()
        for i, qid in enumerate(qids):
            with _quiet(args.verbose):
                est, _, _ = cb.estimate(input_query_sql=queries[qid - 1], query_id=qid, verbose=False)
            estimates.append(est)
            if args.verbose or (i + 1) % 25 == 0 or i + 1 == len(qids):
                print(f"[accuracy_acyclic] prefiltered {bench} bins={bins} {i + 1}/{len(qids)} Q{qid}: est={est:.6g}")
        out = out_dir / f"corrbound_s_{bench}_r5_c{bins}.csv"
        pd.DataFrame({"QueryID": qids, "corrbound_Estimate": estimates}).to_csv(out, index=False)
        print(f"[accuracy_acyclic] wrote {out.relative_to(project_root) if out.is_relative_to(project_root) else out} ({time.perf_counter() - t0:.1f} s)")

        # UCISketch's own estimates for the full queries on the same pre-filtered inputs (third party, re-collected)
        if src_full.exists():
            u = pd.read_csv(src_full)
            u["QueryID"] = u["query"].str.rsplit("-", n=1).str[1].astype(int)
            u = u[u["bins"] == bins].sort_values("QueryID")
            u = u[u["QueryID"].isin(qids)]
            ms = (u["init_time"] + u["stream_time"] + u["inference_time"]) * 1000
            out_u = out_dir / f"ucisketch_{bench}_r5_c{bins}.csv"
            pd.DataFrame({"QueryID": u["QueryID"], "ucisketch_Estimate": u["estimate"], "estimation_time_ms": ms}).to_csv(out_u, index=False)
            print(f"[accuracy_acyclic] wrote {out_u.relative_to(project_root) if out_u.is_relative_to(project_root) else out_u} (re-collected from {src_full.name})")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="CorrBound-s (sketch) accuracy experiment: builds Fast-AMS sketch statistics and estimates "
        "the JOBlight/STATS workload (Fig 1, Tables 1-2), or the pre-filtered setting of Fig 3.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Examples" + __doc__.split("Examples", 1)[1],
    )
    ap.add_argument("--benchmark", choices=["joblight", "stats"], required=True)
    ap.add_argument("--mode", choices=["sketch", "prefiltered"], default="sketch",
                    help="sketch: CorrBound-s with precomputed sketches (Fig 1); prefiltered: Fig 3 setting (default: sketch)")
    ap.add_argument("--rows", type=int, default=5, help="sketch rows = independent estimates, median trick (paper: 5)")
    ap.add_argument("--cols", type=int, default=None, help="sketch columns/bins (default: 4096 JOBlight, 512 STATS as in the paper)")
    ap.add_argument("--bins", type=int, nargs="+", default=[10000],
                    help="--mode prefiltered: sketch bins, any of 100 1000 10000 100000 1000000 10000000 (Fig 3: 10000)")
    ap.add_argument("--results-dir", default="results/reproduced", help="output root (default: results/reproduced)")
    ap.add_argument("--quick", action="store_true", help=f"only the first {QUICK_N} queries (sketches are still built in full)")
    ap.add_argument("--queries", default=None, help="comma-separated query ids (overrides --quick)")
    ap.add_argument("--seed", type=int, default=0, help="torch seed for the hash functions (default 0; -1 = no fixed seed)")
    ap.add_argument("--repeats", type=int, default=3, help="Python/torch path: best of N runs of the sketch inner products per "
                    "query (informational python_torch_best_of_repeats entry; default 3)")
    ap.add_argument("--kernel-n-best", type=int, default=10,
                    help="NumPy kernel timing (numpy_kernel entry of the gip_time JSON): best of N warm calls (default 10)")
    ap.add_argument("--threads", type=int, default=0,
                    help="torch/OpenMP threads (default 0: torch's default, as in the paper's runs; on a loaded shared "
                    "host fewer threads can be faster: STATS build 243 s with 24 threads vs 127-130 s with 4 here)")
    ap.add_argument("--reuse-sketches", action="store_true",
                    help="skip the sketch build if output/sketches holds sketches with the same benchmark/rows/cols/seed")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    _set_env(args.benchmark, args.mode, args.threads)
    t0 = time.perf_counter()
    if args.mode == "sketch":
        run_sketch_experiment(args)
    else:
        run_prefiltered_experiment(args)
    print(f"[accuracy_acyclic] done in {time.perf_counter() - t0:.1f} s")


# ----------------------------------------------------------------------------------------------
# Legacy helper of the original experiment file (paper-era result layout
# results/<config.result_dir>/<bench>/corrbound_<bench>_full_estimations.csv). The former drivers map to
# the CLI above: test_sketch -> --mode sketch --rows R --cols C; test_sketch_special_settings ->
# --mode prefiltered --bins N. Set CORRBOUND_MODE/BENCHMARK before calling it.
# ----------------------------------------------------------------------------------------------
def estimation_experiment(config, verbose: bool = False, override_query_ids: list[int] | None = None):
    import pandas as pd
    from tqdm import tqdm

    from corrbound.acyclic.corrbound import CorrBound
    from corrbound.config.paths import CorrBoundPaths

    benchmark = config.benchmark_name
    estimation_result_path = f"{CorrBoundPaths.RESULTS_DIR}/{config.result_dir}/{benchmark}/"
    os.makedirs(estimation_result_path, exist_ok=True)
    queries = _read_queries(benchmark)
    query_ids = override_query_ids if override_query_ids is not None else range(1, len(queries) + 1)

    corrbound = CorrBound(config)
    estimates, dot_product_estimation_time = [], []
    for query_id in tqdm(query_ids):
        est, _, gip = corrbound.estimate(input_query_sql=queries[query_id - 1], query_id=query_id, verbose=verbose)
        estimates.append(est)
        dot_product_estimation_time.append(gip)
    pd.DataFrame(
        {"QueryID": list(query_ids), "corrbound_Estimate": estimates, "dot_product_estimation_time": dot_product_estimation_time}
    ).to_csv(f"{estimation_result_path}/corrbound_{benchmark}_full_estimations.csv", index=False)


if __name__ == "__main__":
    main()
