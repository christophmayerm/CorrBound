#!/usr/bin/env python
"""Rebuild (and time) the CorrBound / LpBound statistics tables of a benchmark DB (Table 2 input).

Runs build_corrbound_statistics with the paper configuration (tensor_enabled=True,
join_corr_norms_enabled=True): first the lp-norm statistics (norms / *_mcv / *_histogram
tables = LpBound's precomputation), then the intra-relation join correlation norms
(corr_norms table; empty for JOBlight). Writes <results-dir>/precompute/<bench>/statistics_time.json, including
LpBound's space (lpbound_mb = rows of the norms table x 12 lp-norms x 8 bytes, MB = 10^6 bytes).

By default the build runs on a temporary COPY of data/duckdb/<bench>_duckdb.db (the tables are
dropped and recreated, which needs an exclusive write lock; the copy keeps concurrent readers of
the real DB unaffected; the statistics are deterministic, so the timing is the same). Use
--in-place to rebuild the real DB (what scripts/setup_data.sh needs on a fresh machine).

The statistics build rewrites output/statistics_sql/<bench>_lpnorm_queries.sql and
output/join_corr_norm_sql/<bench>_join_corr_norms.sql (column order depends on the hash seed);
this script restores their previous content afterwards unless --keep-sql.

DuckDB settings: --duckdb-threads / --duckdb-memory-limit are applied to the connection of the
build (DuckDB's defaults: all cores, 80% of RAM). --repeat N rebuilds N times (on the same copy, or
in place with --in-place: the DB then holds the last build) and reports the minimum time (all runs
are kept in runs_s).

Examples (repo root):
  .venv/bin/python scripts/build_statistics.py --benchmark stats      # ~100 s
  .venv/bin/python scripts/build_statistics.py --benchmark joblight   # ~30 s (+ ~1 min DB copy)
  .venv/bin/python scripts/build_statistics.py --benchmark stats joblight --repeat 3 --duckdb-threads 24
"""
import argparse
import datetime
import json
import os
import shutil
import sys
import time
from pathlib import Path

import duckdb

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "src"))
os.chdir(REPO)
os.environ.setdefault("CORRBOUND_MODE", "tensor")


def load_avg():
    try:
        return [round(x, 2) for x in os.getloadavg()]
    except OSError:
        return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benchmark", nargs="+", choices=["stats", "joblight"], default=["stats", "joblight"])
    ap.add_argument("--in-place", action="store_true", help="rebuild the statistics in data/duckdb/<bench>_duckdb.db itself")
    ap.add_argument("--tmp-dir", default=str(REPO / "output" / "tmp_statbuild"), help="where the DB copy goes (not /tmp: JOBlight is 4 GB)")
    ap.add_argument("--no-corr-norms", action="store_true", help="LpBound only: skip the join correlation norms")
    ap.add_argument("--keep-sql", action="store_true", help="keep the regenerated output/*_sql/*.sql files")
    ap.add_argument("--keep-copy", action="store_true", help="do not delete the rebuilt DB copy (e.g. to diff it)")
    ap.add_argument("--results-dir", default=None, help="default results/reproduced (results/quick with --quick)")
    ap.add_argument("--quick", action="store_true", help="STATS only (JOBlight needs a 4 GB DB copy)")
    ap.add_argument("--duckdb-threads", type=int, default=None, help="SET threads=N on the build connection (default: DuckDB's, all cores)")
    ap.add_argument("--duckdb-memory-limit", default=None, help="SET memory_limit=... on the build connection, e.g. 32GB")
    ap.add_argument("--repeat", type=int, default=1, help="rebuild N times and report the minimum (timing on a shared host)")
    args = ap.parse_args()
    args.repeat = max(1, args.repeat)
    if args.results_dir is None:
        args.results_dir = "results/quick" if args.quick else "results/reproduced"

    from corrbound.acyclic.stat_generator.main import create_corrbound_statistics
    from corrbound.config.corrbound_config import CorrBoundConfig
    from corrbound.config.paths import CorrBoundPaths
    from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
    from corrbound.join_corr.join_corr_stats_generator import create_join_corr_norms

    benches = ["stats"] if args.quick else args.benchmark
    for bench in benches:
        os.environ["BENCHMARK"] = bench
        db_file = CorrBoundPaths.DATA_DIR / "duckdb" / f"{bench}_duckdb.db"
        if not db_file.exists():
            sys.exit(f"missing {db_file}: run scripts/setup_data.sh first")
        sql_files = [CorrBoundPaths.GENERATED_SQL_DIR / f"{bench}_lpnorm_queries.sql",
                     CorrBoundPaths.JOIN_CORR_NORM_SQL_DIR / f"{bench}_join_corr_norms.sql"]
        snapshot = {p: (p.read_bytes() if p.exists() else None) for p in sql_files}

        target = db_file
        copy_s = 0.0
        orig_init = DatabaseManager.__init__
        orig_load = DatabaseManager.create_or_load_db
        settings = {}
        if args.duckdb_threads:
            settings["threads"] = int(args.duckdb_threads)
        if args.duckdb_memory_limit:
            settings["memory_limit"] = str(args.duckdb_memory_limit)

        def patched_load(self, read_only=False, _orig=orig_load, _settings=settings):
            con = _orig(self, read_only=read_only)
            for k, v in _settings.items():
                con.execute(f"SET {k} = '{v}'" if isinstance(v, str) else f"SET {k} = {v}")
            return con

        if settings:
            DatabaseManager.create_or_load_db = patched_load
        if not args.in_place:
            tmp_dir = Path(args.tmp_dir)
            tmp_dir.mkdir(parents=True, exist_ok=True)
            target = tmp_dir / db_file.name
            t0 = time.time()
            shutil.copyfile(db_file, target)
            copy_s = time.time() - t0
            print(f"[{bench}] copied DB to {target} in {copy_s:.1f} s", flush=True)

            def patched_init(self, benchmark_schema, _t=str(target)):
                orig_init(self, benchmark_schema)
                self.duckdb_file = _t

            DatabaseManager.__init__ = patched_init
        try:
            config = CorrBoundConfig(benchmark_name=bench, sketch_stats_enabled=False, dot_product_enabled=False,
                                     tensor_enabled=True, join_corr_norms_enabled=not args.no_corr_norms)
            la0 = load_avg()
            runs = []
            for _ in range(args.repeat):
                t0 = time.time()
                lp_tags = create_corrbound_statistics(config)
                t1 = time.time()
                corr_tags = create_join_corr_norms(config) if config.join_corr_norms_enabled else {}
                t2 = time.time()
                runs.append({"lp_norm_statistics_s": round(t1 - t0, 3), "corr_norms_s": round(t2 - t1, 3),
                             "wall_s": round(t2 - t0, 3), "load_avg": load_avg(), "lp_tags": lp_tags, "corr_tags": corr_tags})
            # LpBound's space (Table 2), as in LpBound's space_usage.py: rows of the norms table x 12 lp-norms
            # (l0..l10, l_inf) x 8 bytes; MB = 10^6 bytes
            con = duckdb.connect(str(db_file if args.in_place else target), read_only=True)
            norms_rows = con.execute("SELECT COUNT(*) FROM norms").fetchone()[0]
            con.close()
        finally:
            DatabaseManager.__init__ = orig_init
            DatabaseManager.create_or_load_db = orig_load
            if not args.keep_sql:
                for p, content in snapshot.items():
                    if content is None:
                        p.unlink(missing_ok=True)
                    else:
                        p.write_bytes(content)
            if not args.in_place and not args.keep_copy and target.exists():
                target.unlink()
                for ext in (".wal",):
                    Path(str(target) + ext).unlink(missing_ok=True)

        best_lp = min(runs, key=lambda r: r["lp_norm_statistics_s"])
        lp_tags = best_lp["lp_tags"]
        corr_tags = min(runs, key=lambda r: r["corr_norms_s"])["corr_tags"]
        out = {
            "benchmark": bench,
            "wall_s": min(r["wall_s"] for r in runs),
            "lp_norm_statistics_s": best_lp["lp_norm_statistics_s"],
            "corr_norms_s": min(r["corr_norms_s"] for r in runs),
            "lp_norm_sql_sum_s": round(sum(lp_tags.values()), 3),
            "corr_norms_sql_sum_s": round(sum(corr_tags.values()), 3),
            "lp_norm_tags_s": {k: round(v, 3) for k, v in lp_tags.items()},
            "corr_norm_tags_s": {k: round(v, 3) for k, v in corr_tags.items()},
            "lpbound_mb": round(norms_rows * 12 * 8 / 1e6, 6),
            "norms_rows": norms_rows,
            "config": {"tensor_enabled": True, "join_corr_norms_enabled": not args.no_corr_norms, "p_max": config.p_max,
                       "num_mcvs": config.num_mcvs, "num_buckets": config.num_buckets},
            "db": "copy of " + str(db_file.relative_to(REPO)) if not args.in_place else str(db_file.relative_to(REPO)),
            "db_copy_s": round(copy_s, 3),
            "duckdb_settings": settings or "defaults",
            "repeat": args.repeat,
            "runs_s": [{k: r[k] for k in ("lp_norm_statistics_s", "corr_norms_s", "wall_s", "load_avg")} for r in runs],
            "load_avg_start": la0, "load_avg_end": load_avg(),
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "note": "wall seconds on a shared machine (minimum over runs_s when repeat > 1). lp_norm_statistics_s = "
                    "LpBound precomputation; wall_s = lp-norm + corr-norm statistics (CorrBound without the tensors, "
                    "see tensor_time.json).",
        }
        p = Path(args.results_dir).resolve() / "precompute" / bench / "statistics_time.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"[{bench}] statistics: {out['wall_s']} s (lp-norm {out['lp_norm_statistics_s']} s, "
              f"corr norms {out['corr_norms_s']} s; LpBound space {out['lpbound_mb']} MB) -> {p.relative_to(REPO) if p.is_relative_to(REPO) else p}", flush=True)


if __name__ == "__main__":
    main()
