#!/usr/bin/env python
"""Build the CorrBound-d/-e degree-vector pickles (k-way greedy decomposition + 2-way SVD).

Pipeline per benchmark (JOBlight: join variable movie_id; STATS: users_id, posts_id):
  1. MCV/histogram dump   the DB's *_mcv / *_histogram tables -> <out-dir>/mcv_dump/mcv_<bench>/
                          (pickle rows are addressed by these MCV / bucket ids; rebuild the pickles
                          whenever the DB statistics are rebuilt)
  2. degree vectors       one DuckDB GROUP BY query per MCV value / histogram bucket
                          (corrbound.tensor.data_preparation.build_degree_vectors)
  3. k-way decomposition  per rank R: greedy column weights over all 3..6-way relation subsets,
                          sort, truncation to the R heaviest columns, Hoelder supplements (l3/l4/l5
                          norms of the dropped columns), uint16 cast; R = 9000000 keeps every column
                          (CorrBound-e). --impl fast (default) and --impl paper (the original code)
                          write byte-identical pickles.
  4. 2-way SVD            the 2-way degree vectors (the step-2 vectors in the 2-way row order;
                          --two-way-source db queries them again as the paper code did), exact Gram
                          matrix X X^T, top-k eigenpairs (LAPACK dsyevd), X_hat = U sqrt(S) as float32.

Precompute time of Table 2 (the paper's CorrBound-d/-e rows) = the work on the EXTRACTED degree
vectors, i.e. steps 3 + 4 without the DuckDB extraction and without pickle writes:
  corrbound_d_precompute_s[R] = decomposition_s[R] + svd_factorization_s
  corrbound_e_precompute_s    = decomposition_s[9000000] + svd_factorization_s
(svd_factorization_s = Gram matrix + eigendecomposition + scaling of all join variables of the
benchmark). The DuckDB extraction (steps 1-2), the pickle writes and the whole-script totals are
recorded next to them (duckdb_extraction_s, save_s, svd_parts_s, total_s_R<R>) but are not part of
the Table 2 time. With --repeat N the timed steps run N times and the minimum is reported (all runs
are kept in *_runs_s).

Inputs : data/duckdb/<bench>_duckdb.db (base tables + statistics tables, scripts/setup_data.sh /
         scripts/build_statistics.py); data/datasets/mcvs/mcv_<bench>/*.csv (file list)
Outputs: <out-dir>/dict_vectors_k_way_join_<bench>_<R>.pkl   (one per R)
         <out-dir>/dict_vectors_two_way_join_<bench>.pkl
         <out-dir>/DONE_<bench>             (marker: all default pickles exist)
         <results-dir>/precompute/<bench>/tensor_time.json, sizes.json

Examples (from the repo root):
  .venv/bin/python scripts/build_tensors.py --benchmark stats            # all 7 ranks + 2-way
  .venv/bin/python scripts/build_tensors.py --benchmark joblight
  .venv/bin/python scripts/build_tensors.py --benchmark stats --quick    # only R=15000 + 2-way
  .venv/bin/python scripts/build_tensors.py --benchmark stats --R 15000 9000000 --repeat 2   # Table 2 timing, best of 2
Runtimes: see docs/PRECOMPUTE.md.
"""
import argparse
import datetime
import json
import os
import platform
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
os.chdir(REPO)
# BLAS threads are set in main() from --threads, before numpy is imported
DEFAULT_THREADS = max(1, min(12, os.cpu_count() or 1))

DEFAULT_RS = {
    "joblight": [50000, 100000, 250000, 500000, 750000, 1000000, 9000000],
    "stats": [5000, 10000, 15000, 20000, 25000, 30000, 9000000],
}
CORRBOUND_D_R = {"joblight": 250000, "stats": 15000}  # the ranks of CorrBound-d in Fig 1 / Tables 1-2
EXACT_R = 9000000  # >= domain size: exact degree vectors (CorrBound-e)
# SVD rank of the 2-way embedding per join variable, the paper's ranks (= preprocessing/config.py
# svd_k_values): two-way pickles of 40.82 MB (JOBlight) and 43.14 MB (STATS), MB = 2^20 bytes.
DEFAULT_SVD_K = {"joblight": {"movie_id": 1000}, "stats": {"users_id": 1000, "posts_id": 1500}}


def load_avg():
    try:
        return list(os.getloadavg())
    except OSError:
        return None


def pickle_path(out_dir: Path, bench: str, R=None) -> Path:
    if R is None:
        return out_dir / f"dict_vectors_two_way_join_{bench}.pkl"
    return out_dir / f"dict_vectors_k_way_join_{bench}_{R}.pkl"


def read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def write_json(p: Path, obj: dict):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + "\n")
    os.replace(tmp, p)


def write_sizes(bench: str, out_dir: Path, res_dir: Path):
    def entry(p: Path):
        b = p.stat().st_size
        return {"bytes": b, "mb": round(b / 1e6, 3), "mib": round(b / 2**20, 3)}

    sizes = {"benchmark": bench, "tensor_dir": str(out_dir.relative_to(REPO) if out_dir.is_relative_to(REPO) else out_dir),
             "note": "mb = 1e6 bytes, mib = 2^20 bytes (the MB of Table 2); corrbound_d_total = k-way(R) + two-way",
             "two_way_svd": None, "k_way": {}, "corrbound_d_total_mb": {}, "corrbound_d_total_mib": {}}
    tw = pickle_path(out_dir, bench)
    if tw.exists():
        sizes["two_way_svd"] = entry(tw)
    for R in DEFAULT_RS[bench]:
        p = pickle_path(out_dir, bench, R)
        if p.exists():
            sizes["k_way"][str(R)] = entry(p)
            if sizes["two_way_svd"]:
                tot = sizes["k_way"][str(R)]["bytes"] + sizes["two_way_svd"]["bytes"]
                sizes["corrbound_d_total_mb"][str(R)] = round(tot / 1e6, 3)
                sizes["corrbound_d_total_mib"][str(R)] = round(tot / 2**20, 3)
    write_json(res_dir / "sizes.json", sizes)
    return sizes


def update_timing(res_dir: Path, bench: str, **fields):
    p = res_dir / "tensor_time.json"
    t = read_json(p)
    t.setdefault("benchmark", bench)
    t.setdefault("decomposition_s", {})
    t.setdefault("save_s", {})
    for k, v in fields.items():
        if isinstance(v, dict) and isinstance(t.get(k), dict):
            t[k].update(v)
        else:
            t[k] = v
    svd_f = t.get("svd_factorization_s")
    if svd_f is not None:
        # Table 2: work on the extracted degree vectors only (decomposition(R) + 2-way SVD factorization)
        t["corrbound_d_precompute_s"] = {R: round(s + svd_f, 3) for R, s in t["decomposition_s"].items()}
        if str(EXACT_R) in t["corrbound_d_precompute_s"]:
            t["corrbound_e_precompute_s"] = t["corrbound_d_precompute_s"][str(EXACT_R)]
    if "degree_vectors_s" in t or "svd_parts_s" in t:
        t["duckdb_extraction_s"] = round(t.get("mcv_dump_s", 0.0) + t.get("degree_vectors_s", 0.0)
                                         + (t.get("svd_parts_s") or {}).get("degree_vectors_s", 0.0), 3)
    # end-to-end per R (informational): dump + k-way degree vectors + decomposition(R) + write(R) + whole 2-way step
    if "degree_vectors_s" in t and "svd_s" in t:
        for R, s in t["decomposition_s"].items():
            t[f"total_s_R{R}"] = round(t.get("mcv_dump_s", 0.0) + t["degree_vectors_s"] + s + t["save_s"].get(R, 0.0) + t["svd_s"], 3)
    t["load_avg_end"] = load_avg()
    t["host"] = platform.node()
    t["updated"] = datetime.datetime.now().isoformat(timespec="seconds")
    t["precompute_definition"] = (
        "corrbound_d_precompute_s[R] = decomposition_s[R] + svd_factorization_s; corrbound_e_precompute_s = "
        "corrbound_d_precompute_s[9000000]. This is the Table 2 CorrBound-d/-e time: the work on the extracted "
        "degree vectors (greedy column weighting over all 3..6-way relation subsets, sort, truncation to rank R, "
        "Hoelder l3/l4/l5 supplements, uint16 cast; 2-way: exact Gram matrix + top-k eigendecomposition + scaling "
        "+ float32 cast, all join variables). Not included: the degree-vector extraction "
        "(duckdb_extraction_s = mcv_dump_s + degree_vectors_s [DuckDB queries] + svd_parts_s.degree_vectors_s "
        "[2-way row order: reordering of the k-way vectors, or DuckDB queries with --two-way-source db]) and the "
        "pickle writes (save_s, svd_parts_s.save_s).")
    t["note"] = ("wall seconds on a shared machine (see load averages). With repeat > 1, decomposition_s and "
                 "svd_factorization_s are the minimum over the runs in *_runs_s. degree_vectors_s: DuckDB "
                 "degree-vector queries (shared by all R); svd_s: the whole 2-way step (2-way vectors + "
                 "factorization + write); total_s_R<R>: end-to-end build time of one rank (informational).")
    write_json(p, t)
    return t


def maybe_mark_done(bench: str, out_dir: Path, pending=()):
    """DONE_<bench> once every default pickle exists and nothing scheduled in this run is still pending."""
    need = [pickle_path(out_dir, bench)] + [pickle_path(out_dir, bench, R) for R in DEFAULT_RS[bench]]
    if not pending and all(p.exists() for p in need):
        (out_dir / f"DONE_{bench}").write_text(datetime.datetime.now().isoformat(timespec="seconds") + "\n")
        return True
    return False


def order_rs(bench: str, rs: list[int]) -> list[int]:
    """Exact (9M) first, then the CorrBound-d rank, then the rest (the most-used pickles are ready first)."""
    first = [r for r in (EXACT_R, CORRBOUND_D_R[bench]) if r in rs]
    return first + [r for r in rs if r not in first]


def dump_mcvs_from_db(bench: str, db_path: Path, csv_dir: Path, out_dir: Path) -> dict:
    """Write the DB's *_mcv / *_histogram tables as CSVs in the layout of data/datasets/mcvs."""
    import duckdb
    import numpy as np
    import pandas as pd

    out_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path), read_only=True)
    report = {"db": str(db_path), "from_db": [], "copied_csv_no_db_table": []}
    for f in sorted(os.listdir(csv_dir)):
        if not f.endswith(".csv"):
            continue
        table = f[len(bench) + 1:-4]
        shipped = pd.read_csv(csv_dir / f)
        try:
            df = con.execute(f'SELECT * FROM "{table}"').fetch_df()
        except duckdb.CatalogException:
            (out_dir / f).write_bytes((csv_dir / f).read_bytes())
            report["copied_csv_no_db_table"].append(f)
            continue
        if "mcv_id" in df.columns:
            vcol = [c for c in df.columns if c not in ("mcv_id", "freq")][0]
            df = df[["mcv_id", vcol]].rename(columns={vcol: "value"}).sort_values("mcv_id")
            if shipped["value"].isna().any():  # the MCV files end with (max id + 1, NaN) = whole relation
                df = pd.concat([df, pd.DataFrame({"mcv_id": [int(df["mcv_id"].max()) + 1], "value": [np.nan]})])
        else:
            df = df[["bucket_id", "lower_bound", "upper_bound"]].sort_values("bucket_id")
            for c in ("lower_bound", "upper_bound"):
                if str(df[c].dtype).startswith("datetime"):
                    df[c] = df[c].dt.strftime("%Y-%m-%d %H:%M:%S").where(df[c].notna(), None)
        df.to_csv(out_dir / f, index=False)
        report["from_db"].append(f)
    con.close()
    write_json(out_dir / "dump_report.json", report)
    return report


def build(bench: str, args):
    from corrbound.tensor.data_preparation import build_degree_vectors, decompose_and_save
    from corrbound.tensor.data_preparation_svd import prepare_tensor_decompositions_svd, two_way_vectors_from_kway

    os.environ["BENCHMARK"] = bench
    out_dir = Path(args.out_dir).resolve()
    res_dir = Path(args.results_dir).resolve() / "precompute" / bench
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"DONE_{bench}").unlink(missing_ok=True)
    if not args.skip_kway and not args.skip_twoway:
        (res_dir / "tensor_time.json").unlink(missing_ok=True)  # a full run records only what it measured

    rs = args.R or ([CORRBOUND_D_R[bench]] if args.quick else DEFAULT_RS[bench])
    rs = order_rs(bench, [int(r) for r in rs])
    svd_k = args.svd_k if args.svd_k is not None else DEFAULT_SVD_K[bench]
    pool_threads = max(1, min(2 * args.threads, os.cpu_count() or 1))
    t_start = time.time()
    db_path = Path(args.db).resolve() if args.db else REPO / "data" / "duckdb" / f"{bench}_duckdb.db"
    csv_dir = Path(args.mcv_dir).resolve() if args.mcv_dir else REPO / "data" / "datasets" / "mcvs" / f"mcv_{bench}"
    mcv_dir = csv_dir
    dump_s = 0.0
    if args.mcv_source == "db":
        t0 = time.time()
        mcv_dir = out_dir / "mcv_dump" / f"mcv_{bench}"
        rep = dump_mcvs_from_db(bench, db_path, csv_dir, mcv_dir)
        dump_s = time.time() - t0
        print(f"[{bench}] dumped {len(rep['from_db'])} MCV/histogram tables from the DB to {mcv_dir} ({dump_s:.1f} s)", flush=True)
    update_timing(res_dir, bench, load_avg_start=load_avg(), svd_k=svd_k, svd_solver=args.svd_solver,
                  svd_dedup=not args.svd_no_dedup, decomposition_impl=args.impl, two_way_source=args.two_way_source,
                  blas_threads=args.threads, pool_threads=pool_threads, repeat=args.repeat,
                  mcv_source=args.mcv_source, mcv_dump_s=round(dump_s, 3),
                  db=str(db_path.relative_to(REPO)) if db_path.is_relative_to(REPO) else str(db_path))

    state = {}
    need_dv = not args.skip_kway or (not args.skip_twoway and args.two_way_source == "kway")
    if need_dv:
        print(f"[{bench}] extracting the degree vectors from the DB ...", flush=True)
        t0 = time.time()
        state["blocks"] = {}
        state["dv"] = build_degree_vectors(bench, db_path, mcv_dir, verbose=args.verbose, blocks_out=state["blocks"])
        dv_s = time.time() - t0
        print(f"[{bench}] degree vectors (DuckDB): {dv_s:.1f} s", flush=True)
        update_timing(res_dir, bench, degree_vectors_s=round(dv_s, 3))

    def kway_rs(rs_now):
        if not rs_now or args.skip_kway:
            return
        for R in rs_now:
            runs = []
            for i in range(args.repeat):
                decomp_s, save_s, path = decompose_and_save(state["dv"], R, bench, out_dir, verbose=args.verbose,
                                                            impl=args.impl, threads=pool_threads,
                                                            save=(i == args.repeat - 1))
                runs.append(round(decomp_s, 3))
            print(f"[{bench}] R={R}: decomposition {min(runs):.2f} s (runs {runs}), save {save_s:.1f} s -> {path}", flush=True)
            update_timing(res_dir, bench, decomposition_s={str(R): min(runs)}, decomposition_runs_s={str(R): runs},
                          save_s={str(R): round(save_s, 3)})
            write_sizes(bench, out_dir, res_dir)
            pending.discard(str(R))
            maybe_mark_done(bench, out_dir, pending)

    pending = set() if args.skip_kway else {str(r) for r in rs}
    if not args.skip_twoway:
        pending.add("two_way")
    early = [r for r in rs if r in (EXACT_R, CORRBOUND_D_R[bench])]
    kway_rs(early)
    if not args.skip_twoway:
        print(f"[{bench}] 2-way SVD embedding (k={svd_k}, solver={args.svd_solver}, BLAS threads {args.threads}) ...", flush=True)
        runs, per_jv, best = [], [], None
        for i in range(args.repeat):
            t0 = time.time()
            tw = None
            if args.two_way_source == "kway":
                tw = two_way_vectors_from_kway(bench, state["dv"], state["blocks"], mcv_dir)
            tw_s = time.time() - t0
            tt = prepare_tensor_decompositions_svd(bench, k=svd_k, db_path=db_path, mcv_directory=mcv_dir,
                                                   output_dir=out_dir, verbose=args.verbose, solver=args.svd_solver,
                                                   dict_vectors=tw, threads=pool_threads, dedup=not args.svd_no_dedup)
            del tw
            if args.two_way_source == "kway":
                tt["degree_vectors_s"] = tw_s
            runs.append(round(tt["factorization_s"], 3))
            per_jv.append(tt.pop("per_join_var"))
            svd_s = time.time() - t0
            if best is None or tt["factorization_s"] < best[0]["factorization_s"]:
                best = (tt, svd_s)
        tt, svd_s = best  # parts of the fastest run
        print(f"[{bench}] 2-way: factorization {min(runs):.2f} s (runs {runs}); step {svd_s:.1f} s {per_jv[-1]}", flush=True)
        update_timing(res_dir, bench, svd_s=round(svd_s, 3), svd_factorization_s=min(runs), svd_factorization_runs_s=runs,
                      svd_parts_s={k: round(v, 3) for k, v in tt.items()}, svd_per_join_var=per_jv)
        write_sizes(bench, out_dir, res_dir)
        pending.discard("two_way")
        maybe_mark_done(bench, out_dir, pending)
    kway_rs([r for r in rs if r not in early])
    state.clear()

    sizes = write_sizes(bench, out_dir, res_dir)
    done = maybe_mark_done(bench, out_dir, pending)
    t = update_timing(res_dir, bench, script_wall_s_last_run=round(time.time() - t_start, 3), rs_last_run=rs)
    print(f"[{bench}] finished in {time.time() - t_start:.1f} s; DONE marker: {done}")
    print(json.dumps({k: t[k] for k in ("corrbound_d_precompute_s", "corrbound_e_precompute_s", "duckdb_extraction_s") if k in t}))
    print(json.dumps(sizes["corrbound_d_total_mib"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", nargs="+", choices=["stats", "joblight"], default=["stats", "joblight"])
    ap.add_argument("--R", nargs="+", type=int, help="ranks to build (default: the paper's 7 ranks per benchmark)")
    ap.add_argument("--quick", action="store_true", help="only the CorrBound-d rank (15000 / 250000) + the 2-way pickle")
    ap.add_argument("--svd-k", type=int, default=None, help="rank of the 2-way SVD embedding for every join variable (default: paper ranks, JOBlight 1000, STATS users 1000 / posts 1500)")
    ap.add_argument("--svd-solver", choices=["dense", "dense-evr", "arpack"], default="dense",
                    help="dense (default) = exact Gram matrix + LAPACK dsyevd, top-k eigenpairs; dense-evr = dsyevr restricted "
                         "to the top k (slower); arpack = scipy.sparse.linalg.svds, the original implementation (slower)")
    ap.add_argument("--svd-no-dedup", action="store_true",
                    help="do not merge identical rows before the eigendecomposition (dense solvers; same decomposition, larger matrix)")
    ap.add_argument("--two-way-source", choices=["kway", "db"], default="kway",
                    help="kway (default): reuse the k-way degree vectors for the 2-way step; db: query them again (original implementation)")
    ap.add_argument("--impl", choices=["fast", "paper"], default="fast",
                    help="k-way decomposition code: fast (default) or paper (original tensor_decomp_greedy); byte-identical pickles")
    ap.add_argument("--threads", type=int, default=DEFAULT_THREADS,
                    help=f"BLAS threads for the eigendecomposition (default min(12, #cpus) = {DEFAULT_THREADS}); the Gram "
                         "matrix and the k-way decomposition use up to 2x as many Python threads")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run the timed steps (decomposition per R, 2-way factorization) N times and report the minimum")
    ap.add_argument("--mcv-source", choices=["db", "csv"], default="db",
                    help="db (default): dump the DB's MCV/histogram tables first; csv: use --mcv-dir as is")
    ap.add_argument("--skip-kway", action="store_true", help="do not build k-way pickles")
    ap.add_argument("--skip-twoway", action="store_true", help="do not build the 2-way SVD pickle")
    ap.add_argument("--out-dir", default=str(REPO / "output" / "tensor_objs"), help="pickle directory (default output/tensor_objs)")
    ap.add_argument("--results-dir", default=None, help="timings/sizes go to <results-dir>/precompute/<bench>/ "
                    "(default results/reproduced; results/quick with --quick)")
    ap.add_argument("--db", default=None, help="DuckDB file (default data/duckdb/<bench>_duckdb.db)")
    ap.add_argument("--mcv-dir", default=None, help="shipped MCV/histogram CSV dir (default data/datasets/mcvs/mcv_<bench>)")
    ap.add_argument("--verbose", action="store_true", help="print the per-file progress of the original code")
    args = ap.parse_args()
    args.threads = max(1, args.threads)
    args.repeat = max(1, args.repeat)
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(args.threads)  # numpy/scipy are imported after this
    if args.results_dir is None:
        args.results_dir = "results/quick" if args.quick else "results/reproduced"
    for bench in args.benchmark:
        build(bench, args)


if __name__ == "__main__":
    main()
