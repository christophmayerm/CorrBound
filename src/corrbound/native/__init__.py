"""Optimized (native) CorrBound per-query pipeline.

    SQL --cparse.c--> join graph --statidx.c/native.c--> l_p-norm statistics + predicate ids
        --tensor_ip.c/ckernel.c--> DotProdStats (2-way SVD dots, 3/4/5-way generalized
        inner products)                                   ... all in ONE C call (nt_fetch)

The GIP follows the tensor variant of the Python path (corrbound.tensor.tensor): "all" (default;
every predicate of a relation plus the unconstrained vector are candidate degree vectors, each
2..5-way value is the minimum over the candidate combinations) or "most_selective" (one degree
vector per join column). Select it with NativeEstimator(..., variant=) or the environment
variable CORRBOUND_TENSOR_VARIANT, as for CompressedTensor.

Build the shared object with `bash src/corrbound/native/build.sh` and the blobs with
`python -m corrbound.native.export_blobs --benchmark stats|joblight`.

    from corrbound.native import NativeEstimator
    ne = NativeEstimator("stats", R=15000).load()
    statistics, dot_stats, timings = ne.fetch(sql)     # timings: parse_us, fetch_us, gip_us
    estimate, timings = ne.estimate(sql)               # + Python LP (and corr norms)

`estimate` feeds the native statistics into the existing Python Berge LP
(corrbound.solver.main.run_solver). The LP needs the Python JoinGraph, so the query is
additionally parsed with the Python parser (not part of the native timings), and the
intra-relation correlation norms (join_corr_norms_enabled) are fetched with the Python
DuckDB fetcher corrbound.join_corr.sql_corr_norms_fetcher.fetch_corr_norms (timed
separately as corr_us), using the predicate ids resolved natively.
"""
from __future__ import annotations

import ctypes
import math
import os
import re
import time
from ctypes import POINTER, byref, c_char_p, c_double, c_int, c_long, c_void_p, create_string_buffer
from pathlib import Path

from corrbound.config.paths import CorrBoundPaths

HERE = Path(__file__).resolve().parent
LIB_PATH = HERE / "libcorrnative.so"
DEFAULT_R = {"stats": "15000", "joblight": "250000"}
N_RAW = 12

STAT_CAP = 4096
IDX_CAP = 4096
DOT_CAP = 16384
NAMES_CAP = 1 << 22
VARIANT_CODES = {"all": 0, "most_selective": 1}     # == NT_VARIANT_* in native_tensor.h


def native_dir(benchmark: str) -> Path:
    return CorrBoundPaths.OUTPUT_DIR / "native" / benchmark


def blob_paths(benchmark: str, R=None) -> tuple[Path, Path]:
    R = str(R or DEFAULT_R[benchmark])
    d = native_dir(benchmark)
    return d / "stat_index.bin", d / f"tensor_{R}.bin"


def load_library(path: str | os.PathLike | None = None) -> ctypes.CDLL:
    path = Path(path or os.environ.get("CORRBOUND_NATIVE_LIB", LIB_PATH))
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run `bash src/corrbound/native/build.sh`")
    lib = ctypes.CDLL(str(path))
    lib.nt_load.restype = c_void_p
    lib.nt_load.argtypes = [c_char_p, c_char_p]
    lib.nt_free.argtypes = [c_void_p]
    lib.nt_error.restype = c_char_p
    lib.nt_error.argtypes = [c_void_p]
    lib.nt_set_threads.restype = c_int
    lib.nt_set_threads.argtypes = [c_int]
    lib.nt_set_variant.restype = c_int
    lib.nt_set_variant.argtypes = [c_void_p, c_int]
    lib.nt_last_counts.restype = None
    lib.nt_last_counts.argtypes = [c_void_p, POINTER(c_long)]
    pi, pd, pl = POINTER(c_int), POINTER(c_double), POINTER(c_long)
    lib.nt_fetch.restype = c_int
    lib.nt_fetch.argtypes = [
        c_void_p, c_char_p, c_int,
        c_int, pd, pi, pi, pi,
        c_int, pi, pi, pi, pl, pi,
        c_int, pi, pi, pi, pi, pd, pi,
        c_int, c_char_p, pi,
        pd,
    ]
    return lib


def to_estimation_sql(sql: str) -> str:
    """The rewrite CorrBound.estimate applies before parsing ('*' -> COUNT(*), DISTINCT)."""
    q = sql
    if "*" in sql:
        if "COUNT(*)" not in sql and "count(*)" not in sql:
            q = sql.replace("*", "COUNT(*)")
    if "DISTINCT" in q:
        q = re.sub(r"SELECT\s+DISTINCT\s*\((.*?)\)", lambda m: f"SELECT COUNT(DISTINCT({m.group(1)}))",
                   q, flags=re.IGNORECASE)
    return q


class NativeEstimator:
    """ctypes wrapper around libcorrnative.so (nt_load / nt_fetch)."""

    def __init__(self, benchmark: str, R=None, stat_blob=None, tensor_blob=None, lib_path=None,
                 p_max: int = 10, threads: int | None = None, use_tensor: bool = True,
                 corr_norms: bool = True, db_path: str | None = None, variant: str | None = None):
        from corrbound.tensor.tensor import get_tensor_variant
        self.variant = get_tensor_variant(variant)       # argument, else $CORRBOUND_TENSOR_VARIANT, else "all"
        self.benchmark = benchmark
        self.R = str(R or DEFAULT_R.get(benchmark, ""))
        sb, tb = blob_paths(benchmark, self.R)
        self.stat_blob = Path(stat_blob or sb)
        self.tensor_blob = Path(tensor_blob or tb) if use_tensor else None
        self.lib_path = lib_path
        self.p_max = p_max
        self.threads = threads
        self.corr_norms = corr_norms
        self.db_path = db_path
        self._lib = None
        self._h = None
        self._schema = None
        self._con = None
        self.last_ids: list = []        # [(kind 'eq'|'rng', alias, col, id|None)]
        self.last_dot_cols: list = []   # parallel to dot_stats: [cols]

    # ------------------------------------------------------------------ setup
    def load(self) -> "NativeEstimator":
        for p in [self.stat_blob] + ([self.tensor_blob] if self.tensor_blob else []):
            if not p.exists():
                raise FileNotFoundError(
                    f"{p} not found: run `python -m corrbound.native.export_blobs --benchmark {self.benchmark}`")
        self._lib = load_library(self.lib_path)
        tb = str(self.tensor_blob).encode() if self.tensor_blob else None
        self._h = self._lib.nt_load(str(self.stat_blob).encode(), tb)
        if not self._h:
            raise RuntimeError(f"nt_load failed for {self.stat_blob} / {self.tensor_blob}")
        if self.threads:
            self._lib.nt_set_threads(int(self.threads))
        code = VARIANT_CODES[self.variant]
        if self._lib.nt_set_variant(self._h, code) != code:
            raise RuntimeError(f"nt_set_variant({self.variant}) failed")
        self._counts = (c_long * 4)()
        self.st_norm = (c_double * (STAT_CAP * N_RAW))()
        self.st_alias = (c_int * STAT_CAP)(); self.st_col = (c_int * STAT_CAP)(); self.n_stat = c_int()
        self.ix_kind = (c_int * IDX_CAP)(); self.ix_alias = (c_int * IDX_CAP)()
        self.ix_col = (c_int * IDX_CAP)(); self.ix_val = (c_long * IDX_CAP)(); self.n_idx = c_int()
        self.dot_pool = (c_int * DOT_CAP)(); self.dot_k = (c_int * DOT_CAP)()
        self.dot_alias = (c_int * (DOT_CAP * 5))(); self.dot_col = (c_int * (DOT_CAP * 5))()
        self.dot_est = (c_double * DOT_CAP)(); self.n_dot = c_int()
        self.names = create_string_buffer(NAMES_CAP); self.names_len = c_int()
        self.t_us = (c_double * 3)()
        return self

    def close(self):
        if self._h:
            self._lib.nt_free(self._h)
            self._h = None
        if self._con is not None:
            self._con.close()
            self._con = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ native call
    def fetch_raw(self, sql: str) -> dict:
        """One native call; returns the timings only (outputs stay in the buffers)."""
        rc = self._lib.nt_fetch(
            self._h, sql.encode(), self.p_max,
            STAT_CAP, self.st_norm, self.st_alias, self.st_col, byref(self.n_stat),
            IDX_CAP, self.ix_kind, self.ix_alias, self.ix_col, self.ix_val, byref(self.n_idx),
            DOT_CAP, self.dot_pool, self.dot_k, self.dot_alias, self.dot_col, self.dot_est, byref(self.n_dot),
            NAMES_CAP, self.names, byref(self.names_len),
            self.t_us)
        if rc != 0:
            raise RuntimeError(f"nt_fetch rc={rc}: {self._lib.nt_error(self._h).decode()}")
        return {"parse_us": self.t_us[0], "fetch_us": self.t_us[1], "gip_us": self.t_us[2]}

    def last_counts(self) -> dict:
        """Sizes of the last native call: DotProdStats entries (relation subsets), 2-way SVD dots and
        k>=3 inner products actually computed (candidate combinations), candidate rows after merging
        duplicates. With variant "most_selective" the number of products equals the entries."""
        self._lib.nt_last_counts(self._h, self._counts)
        c = list(self._counts)
        return {"n_entries": c[0], "n_ip_2way": c[1], "n_ip_kway": c[2], "n_candidates": c[3]}

    def fetch(self, sql: str):
        """-> (statistics {(alias, col): [12 floats]}, dot_stats [(pool_id, [aliases], est)],
        timings {parse_us, fetch_us, gip_us}). Pool ids are the NATIVE numbering (vertices in
        FROM order, join columns sorted); `estimate` remaps them to the Python JoinGraph."""
        timings = self.fetch_raw(sql)
        raw = self.names.raw[: self.names_len.value]

        def S(off):
            return raw[off: raw.index(b"\0", off)].decode()

        statistics = {}
        for i in range(self.n_stat.value):
            vals = [self.st_norm[i * N_RAW + c] for c in range(N_RAW)]
            statistics[(S(self.st_alias[i]), S(self.st_col[i]))] = [None if math.isnan(v) else v for v in vals]
        self.last_ids = []
        for i in range(self.n_idx.value):
            v = self.ix_val[i]
            self.last_ids.append(("eq" if self.ix_kind[i] == 0 else "rng", S(self.ix_alias[i]),
                                  S(self.ix_col[i]), None if v < 0 else int(v)))
        dot_stats, cols = [], []
        for e in range(self.n_dot.value):
            k = self.dot_k[e]
            dot_stats.append((int(self.dot_pool[e]), [S(self.dot_alias[e * 5 + l]) for l in range(k)],
                              float(self.dot_est[e])))
            cols.append([S(self.dot_col[e * 5 + l]) for l in range(k)])
        self.last_dot_cols = cols
        return statistics, dot_stats, timings

    # ------------------------------------------------------------------ full estimate
    def _schema_json(self):
        if self._schema is None:
            import json
            with open(CorrBoundPaths.SCHEMAS_DIR / f"{self.benchmark}_schema.json") as f:
                self._schema = json.load(f)
        return self._schema

    def _duckdb(self):
        if self._con is None:
            import duckdb
            path = self.db_path or (CorrBoundPaths.DATA_DIR / "duckdb" /
                                    f"{CorrBoundPaths.WORKLOAD_TO_DB_MAP[self.benchmark]}_duckdb.db")
            self._con = duckdb.connect(str(path), read_only=True)
        return self._con

    def apply_ids(self, jg) -> None:
        """Copy the natively resolved mcv_id / range_id onto the Python JoinGraph."""
        pending: dict = {}
        for kind, alias, col, val in self.last_ids:
            pending.setdefault((kind, alias, col), []).append(val)
        for v in jg.vertices.values():
            for p in v.equalities:
                val = pending.get(("eq", v.alias, p.col_id), [None]).pop(0)
                if val is not None:
                    p.set_mcv_id(val)
            for p in v.inequalities:
                val = pending.get(("rng", v.alias, p.col_id), [None]).pop(0)
                if val is not None:
                    p.set_range_id(val)

    def remap_dot_stats(self, jg, dot_stats):
        """Native pool ids -> the Python JoinGraph's pool ids (via (alias, col) of member 0)."""
        return [(jg.join_pool_map[(aliases[0], cols[0])], aliases, est)
                for (pid, aliases, est), cols in zip(dot_stats, self.last_dot_cols)]

    def estimate(self, sql: str, verbose: bool = False):
        """-> (estimate, timings) with timings = native parse/fetch/gip us + py_parse_us,
        corr_us (Python DuckDB corr-norm lookups), lp_us (Python Berge LP, OR-Tools GLOP)."""
        from corrbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
        from corrbound.solver.main import run_solver

        statistics, dot_stats, timings = self.fetch(sql)
        t0 = time.perf_counter()
        jg = parse_sql_query_to_join_graph(to_estimation_sql(sql), self._schema_json())
        t1 = time.perf_counter()
        dots = self.remap_dot_stats(jg, dot_stats)
        corr = {}
        if self.corr_norms:
            from corrbound.join_corr.sql_corr_norms_fetcher import fetch_corr_norms
            self.apply_ids(jg)
            corr = fetch_corr_norms(self._duckdb(), jg, self.p_max)
        t2 = time.perf_counter()
        est, _ = run_solver(jg, statistics, dots, corr, method="berge", demo_mode=False, verbose=verbose)
        t3 = time.perf_counter()
        timings.update(py_parse_us=(t1 - t0) * 1e6, corr_us=(t2 - t1) * 1e6, lp_us=(t3 - t2) * 1e6)
        return est, timings


__all__ = ["NativeEstimator", "load_library", "blob_paths", "native_dir", "to_estimation_sql"]
