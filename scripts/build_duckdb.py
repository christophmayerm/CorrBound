#!/usr/bin/env python3
"""Build (or verify / copy) the DuckDB database data/duckdb/<db>_duckdb.db of a benchmark.

The database is built from the CSVs in data/datasets/<dir>/ with
corrbound.duckdb_adapter.duckdb_manager.DatabaseManager (CREATE TABLE + COPY + indexes).
It only holds the base relations; the CorrBound statistics tables (norms, *_mcv,
*_histogram, join-correlation norms) are added later by build_corrbound_statistics().

Examples (from the repo root):
  .venv/bin/python scripts/build_duckdb.py --benchmark stats
  .venv/bin/python scripts/build_duckdb.py --benchmark joblight --force
  .venv/bin/python scripts/build_duckdb.py --benchmark stats --copy-from /path/to/stats_duckdb.db
"""
import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import duckdb  # noqa: E402

from corrbound.config.benchmark_schema import load_benchmark_schema  # noqa: E402
from corrbound.config.corrbound_config import CorrBoundConfig  # noqa: E402
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager  # noqa: E402


def check_db(path: str, relations: list[str]) -> str | None:
    """Return None if the DB opens and every base relation exists and is non-empty, else a reason."""
    if not os.path.exists(path):
        return "missing"
    try:
        con = duckdb.connect(path, read_only=True)
    except Exception as e:  # e.g. unsupported storage version or corrupt file
        return f"cannot open ({type(e).__name__}: {str(e)[:200]})"
    try:
        tables = {r[0].lower() for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
        for rel in relations:
            if rel.lower() not in tables:
                return f"table {rel} missing"
            if con.execute(f"SELECT count(*) FROM {rel}").fetchone()[0] == 0:
                return f"table {rel} empty"
    finally:
        con.close()
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", required=True, choices=["stats", "joblight"])
    ap.add_argument("--force", action="store_true", help="rebuild even if a valid database exists")
    ap.add_argument("--copy-from", metavar="DB", help="fast path: copy an existing DuckDB file (if it opens and is complete) instead of building from CSV")
    ap.add_argument("--timing-json", metavar="FILE", help="write {benchmark, seconds, method, duckdb} to this JSON file")
    args = ap.parse_args()

    schema = load_benchmark_schema(CorrBoundConfig(benchmark_name=args.benchmark))
    relations = list(schema["relations"].keys())
    mgr = DatabaseManager(schema)
    target = mgr.duckdb_file
    os.makedirs(os.path.dirname(target), exist_ok=True)

    if not args.force:
        reason = check_db(target, relations)
        if reason is None:
            print(f"[build_duckdb] {target} is complete (duckdb {duckdb.__version__}) -> nothing to do")
            return 0
        print(f"[build_duckdb] {target}: {reason} -> (re)building")

    tmp = target + ".tmp"
    for f in (tmp, tmp + ".wal"):
        if os.path.exists(f):
            os.remove(f)

    t0 = time.time()
    method = "csv"
    if args.copy_from:
        reason = check_db(args.copy_from, relations)
        if reason is None:
            print(f"[build_duckdb] copying {args.copy_from} -> {target}")
            shutil.copyfile(args.copy_from, tmp)
            method = "copy"
        else:
            print(f"[build_duckdb] cannot reuse {args.copy_from}: {reason} -> building from CSV")

    if method == "csv":
        csv_dir = ROOT / "data" / "datasets" / mgr.csv_data_dir
        missing = [r for r in relations if not (csv_dir / f"{r.lower()}.csv").exists()]
        if missing:
            print(f"[build_duckdb] ERROR: missing CSVs in {csv_dir}: {missing} (run scripts/setup_data.sh)", file=sys.stderr)
            return 1
        print(f"[build_duckdb] building {target} from {csv_dir} with duckdb {duckdb.__version__}")
        mgr.duckdb_file = tmp  # build into a temp file, rename when complete
        con = mgr.create_or_load_db(read_only=False)
        con.close()

    for f in (target, target + ".wal"):
        if os.path.exists(f):
            os.remove(f)
    os.replace(tmp, target)
    if os.path.exists(tmp + ".wal"):  # normally checkpointed on close; keep it with the DB otherwise
        os.replace(tmp + ".wal", target + ".wal")
    secs = time.time() - t0

    reason = check_db(target, relations)
    if reason is not None:
        print(f"[build_duckdb] ERROR: built database is incomplete: {reason}", file=sys.stderr)
        return 1
    print(f"[build_duckdb] {args.benchmark}: {method} done in {secs:.1f} s -> {target}")
    if args.timing_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.timing_json)), exist_ok=True)
        with open(args.timing_json, "w") as f:
            json.dump({"benchmark": args.benchmark, "seconds": round(secs, 2), "method": method, "duckdb": duckdb.__version__}, f, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
