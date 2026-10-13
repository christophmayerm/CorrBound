"""Build the native blobs of a benchmark:

    output/native/<bench>/stat_index.bin   <- data/duckdb/<db>_duckdb.db (norms, *_mcv, *_histogram)
                                              + benchmarks/schemas/<bench>_schema.json
    output/native/<bench>/tensor_<R>.bin   <- output/tensor_objs/dict_vectors_k_way_join_<bench>_<R>.pkl
                                              + output/tensor_objs/dict_vectors_two_way_join_<bench>.pkl

Usage (repo root):
    python -m corrbound.native.export_blobs --benchmark stats            # R = 15000
    python -m corrbound.native.export_blobs --benchmark joblight --R 250000 --verify
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

if __package__ in (None, ""):  # allow `python src/corrbound/native/export_blobs.py`
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from corrbound.config.paths import CorrBoundPaths  # noqa: E402
from corrbound.native import DEFAULT_R, native_dir  # noqa: E402


def default_db(benchmark: str) -> Path:
    return CorrBoundPaths.DATA_DIR / "duckdb" / f"{CorrBoundPaths.WORKLOAD_TO_DB_MAP[benchmark]}_duckdb.db"


def export_stat(benchmark: str, db: Path, out: Path) -> dict:
    import duckdb
    from corrbound.native.export_blob import export_blob

    with open(CorrBoundPaths.SCHEMAS_DIR / f"{benchmark}_schema.json") as f:
        schema = json.load(f)
    t0 = time.perf_counter()
    con = duckdb.connect(str(db), read_only=True)
    try:
        hdr = export_blob(con, str(out), schema)
    finally:
        con.close()
    return {"seconds": time.perf_counter() - t0, "bytes": out.stat().st_size, "db": str(db),
            "norm_rows": hdr["rows_count"], "blocks": hdr["blockdir_count"], "mcv_tables": hdr["mcvdir_count"],
            "hist_tables": hdr["histdir_count"], "warnings": hdr["warnings"]}


def export_tensor(benchmark: str, R: str, out: Path, verify: bool, tensor_dir: Path | None = None) -> dict:
    from corrbound.native.export_tensor_blob import benchmark_join_map, build_blob, load_pickles, verify_roundtrip

    tdir = Path(tensor_dir) if tensor_dir else CorrBoundPaths.OUTPUT_DIR / "tensor_objs"
    kpath = tdir / f"dict_vectors_k_way_join_{benchmark}_{R}.pkl"
    tpath = tdir / f"dict_vectors_two_way_join_{benchmark}.pkl"
    t0 = time.perf_counter()
    dv, dv2 = load_pickles(str(kpath), str(tpath))
    t1 = time.perf_counter()
    hdr = build_blob(str(out), dv, dv2, benchmark_join_map(benchmark))
    t2 = time.perf_counter()
    info = {"load_pickles_seconds": t1 - t0, "seconds": t2 - t1, "bytes": out.stat().st_size,
            "kway_pickle": str(kpath), "twoway_pickle": str(tpath),
            **{k: int(hdr[k]) for k in ("D", "n_gid", "n_jvc2", "n_dv", "total_rows", "nnz", "kmap_n", "twomap_n")}}
    if verify:
        verify_roundtrip(str(out), dv, dv2, benchmark_join_map(benchmark))
        info["verify_seconds"] = time.perf_counter() - t2
    return info


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=sorted(DEFAULT_R))
    ap.add_argument("--R", default=None, help="k-way rank of the tensor pickle (default: stats 15000, joblight 250000)")
    ap.add_argument("--db", default=None, help="DuckDB statistics DB (default data/duckdb/<db>_duckdb.db)")
    ap.add_argument("--out-dir", default=None, help="default output/native/<benchmark>")
    ap.add_argument("--only", choices=["stat", "tensor"], default=None)
    ap.add_argument("--verify", action="store_true", help="round-trip check of the tensor blob against the pickles")
    ap.add_argument("--tensor-dir", default=None, help="directory of the pickles (default output/tensor_objs)")
    a = ap.parse_args(argv)

    R = str(a.R or DEFAULT_R[a.benchmark])
    out_dir = Path(a.out_dir) if a.out_dir else native_dir(a.benchmark)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = {"benchmark": a.benchmark, "R": R}
    if a.only in (None, "stat"):
        db = Path(a.db) if a.db else default_db(a.benchmark)
        info["stat_index"] = export_stat(a.benchmark, db, out_dir / "stat_index.bin")
        print(f"stat_index.bin: {info['stat_index']}")
    if a.only in (None, "tensor"):
        info["tensor"] = export_tensor(a.benchmark, R, out_dir / f"tensor_{R}.bin", a.verify, a.tensor_dir)
        print(f"tensor_{R}.bin: {info['tensor']}")
    with open(out_dir / f"export_{a.only or 'all'}_{R}.json", "w") as f:
        json.dump(info, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
