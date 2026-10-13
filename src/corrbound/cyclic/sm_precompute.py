"""Precomputation for the subgraph-matching (SM, DBLP) experiment of Fig 2 / Table 2.

Reproduces, as a library, what the authors did in the notebook
``_cyclic_inter/dev.ipynb`` of their working repository and in
``benchmarks/experiments/accuracy_cyclic.py``:

1. DuckDB database ``dblp_vertex(i, l, d)`` / ``dblp_edge(s, t)`` loaded from
   ``data/datasets/dblp/{dblp_vertex.csv, dblp_edge_undirected.csv}``
   (``utility.create_db(..., directed=False)``).
2. LpBound statistics: l_p norms (p = 1..30, inf) of the degree sequences of
   ``edge.s`` / ``edge.t`` for every pair of vertex labels (``StatsGenerator``).
   These are the only statistics used by LpBound and CorrBound for the SM queries.
3. CorrBound inter-relation statistics: for every label pair (a, b) the degree
   vector of ``s`` over all edges (s, t) with label(s)=a, label(t)=b
   (a 225 x 317080 sparse CSR matrix ``X_A`` + ``map_rows``), used for the
   generalized inner products (``LPBuilder.add_inter_relation_constraints``).
4. CorrBound intra-relation statistics ("corr norms"): for every label pair
   (a, b) and p, q in 1..10:  sum_{(s,t) in E_ab} deg_s(s)^p * deg_t(t)^q
   (``LPBuilder.add_intra_relation_constraints``).

All artifacts go to ``output/sm/`` (see the ``*_PATH`` constants below).
"""

from __future__ import annotations

import itertools
import json
import os
import pickle
import time
from pathlib import Path

import duckdb
import numpy as np
from scipy.sparse import csr_matrix

from corrbound.config.paths import CorrBoundPaths

DATASET = "dblp"
DEFAULT_DB_PATH: Path = CorrBoundPaths.DATA_DIR / "duckdb" / "sm_dblp_duckdb.db"
SM_OUTPUT_DIR: Path = CorrBoundPaths.OUTPUT_DIR / "sm"
STATS_PKL_PATH: Path = SM_OUTPUT_DIR / f"{DATASET}_stats.pkl"          # written by StatsGenerator
DEGREE_VECTORS_PATH: Path = SM_OUTPUT_DIR / f"dict_sm_{DATASET}.pkl"   # {"map_rows", "X_A"}
CORR_NORMS_PATH: Path = SM_OUTPUT_DIR / f"corr_norms_{DATASET}.json"  # {"a_b": [[p, q, norm], ...]}

CORR_MAX_P = 10


def build_db(db_path: Path = DEFAULT_DB_PATH, directed: bool = False) -> float:
    """(Re)creates the DBLP tables in ``db_path``; returns the load time in seconds."""
    from corrbound.cyclic.utility import create_db

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    create_db([DATASET], db_name=str(db_path), directed=directed)
    return time.perf_counter() - t0


def db_is_ready(db_path: Path = DEFAULT_DB_PATH) -> bool:
    if not Path(db_path).exists():
        return False
    try:
        con = duckdb.connect(str(db_path), read_only=True)
        n_v = con.execute(f"SELECT COUNT(*) FROM {DATASET}_vertex").fetchone()[0]
        n_e = con.execute(f"SELECT COUNT(*) FROM {DATASET}_edge").fetchone()[0]
        con.close()
        return n_v > 0 and n_e > 0
    except Exception:
        return False


def compute_lpbound_statistics(db_path: Path = DEFAULT_DB_PATH):
    """Runs StatsGenerator (the paper code) once. Returns (statistics, timings)."""
    from corrbound.cyclic.StatsGenerator import StatsGenerator
    from corrbound.cyclic.utility import schema

    SM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stats_gen = StatsGenerator(schema, db_path=str(db_path), data_path=SM_OUTPUT_DIR)
    t0 = time.perf_counter()
    stats_gen.get_stats(DATASET)
    total = time.perf_counter() - t0
    stats_gen.con.close()
    timings = dict(getattr(stats_gen, "timings", {}))
    timings["compute_stats_total_s"] = total
    return stats_gen.statistics, timings


def load_lpbound_statistics(path: Path = STATS_PKL_PATH):
    import joblib

    return joblib.load(str(path))


def _labels(con) -> list[int]:
    # same order as the notebook: list(set(df_vertex.l.tolist()))
    labels = con.execute(f"SELECT l FROM {DATASET}_vertex").df()["l"].tolist()
    return list(set(labels))


def compute_degree_vectors(db_path: Path = DEFAULT_DB_PATH):
    """Degree vectors of edge.s per (label(s), label(t)) pair, as in dev.ipynb.

    Returns (dict_sm, seconds) with dict_sm = {"map_rows": {(a, b): row}, "X_A": csr uint64}.
    """
    con = duckdb.connect(str(db_path), read_only=True)
    domain_size = con.execute(f"SELECT COUNT(DISTINCT i) FROM {DATASET}_vertex").fetchone()[0]
    cart_prod = list(itertools.product(_labels(con), repeat=2))
    sql = f"""
        SELECT s, count(*) AS s_degree
        FROM {DATASET}_edge e JOIN {DATASET}_vertex v_s ON e.s = v_s.i
        JOIN {DATASET}_vertex v_t ON e.t = v_t.i
        WHERE v_s.l = {{a}} AND v_t.l = {{b}}
        GROUP BY s ORDER BY s
    """
    t0 = time.perf_counter()
    rows = []
    for a, b in cart_prod:
        df = con.execute(sql.format(a=a, b=b)).df()
        vec = np.zeros(domain_size, dtype=np.int64)
        vec[df["s"].to_numpy()] = df["s_degree"].to_numpy()
        rows.append(vec)
    X_A = csr_matrix(np.array(rows)).astype(np.uint64)
    seconds = time.perf_counter() - t0
    con.close()
    return {"map_rows": dict(zip(cart_prod, range(len(cart_prod)))), "X_A": X_A}, seconds


def compute_corr_norms(db_path: Path = DEFAULT_DB_PATH, max_p: int = CORR_MAX_P):
    """Intra-relation corr norms per label pair: {"a_b": [[p, q, sum deg_s^p deg_t^q], ...]}."""
    con = duckdb.connect(str(db_path), read_only=True)
    cart_prod = list(itertools.product(_labels(con), repeat=2))
    pq = [(p, q) for p in range(1, max_p + 1) for q in range(1, max_p + 1)]
    select = ",\n".join(f"SUM(POWER(ds.cnt, {p}) * POWER(dt.cnt, {q})) AS c_{p}_{q}" for p, q in pq)
    sql = f"""
        WITH E AS (
            SELECT e.s, e.t
            FROM {DATASET}_edge e JOIN {DATASET}_vertex v_s ON e.s = v_s.i
            JOIN {DATASET}_vertex v_t ON e.t = v_t.i
            WHERE v_s.l = {{a}} AND v_t.l = {{b}}),
        ds AS (SELECT s, COUNT(*) AS cnt FROM E GROUP BY s),
        dt AS (SELECT t, COUNT(*) AS cnt FROM E GROUP BY t)
        SELECT {select}
        FROM E JOIN ds ON E.s = ds.s JOIN dt ON E.t = dt.t
    """
    t0 = time.perf_counter()
    out = {}
    for a, b in cart_prod:
        vals = con.execute(sql.format(a=a, b=b)).fetchone()
        out[f"{a}_{b}"] = [[p, q, float(v) if v is not None else 0.0] for (p, q), v in zip(pq, vals)]
    seconds = time.perf_counter() - t0
    con.close()
    return out, seconds


def csr_nbytes(m, data_itemsize: int | None = None) -> int:
    """In-memory bytes of a CSR matrix (data + indices + indptr)."""
    data = m.data.nbytes if data_itemsize is None else m.nnz * data_itemsize
    return int(data + m.indices.nbytes + m.indptr.nbytes)


def ensure_precompute(db_path: Path = DEFAULT_DB_PATH, need_corrbound: bool = True,
                      force: bool = False, log=print) -> dict:
    """Builds whatever is missing (or everything with force=True).

    Returns {"statistics": ..., "dict_sm": ... | None, "corr_norms": ... | None,
             "timings": {...only for steps that ran...}}.
    """
    db_path = Path(db_path)
    SM_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timings: dict = {}

    if force or not db_is_ready(db_path):
        log(f"[sm] loading DBLP into DuckDB {db_path}")
        timings["db_load_s"] = build_db(db_path)

    if force or not STATS_PKL_PATH.exists():
        log("[sm] computing LpBound l_p-norm statistics (StatsGenerator)")
        statistics, t = compute_lpbound_statistics(db_path)
        timings["lpbound_statistics"] = t
    else:
        statistics = load_lpbound_statistics()

    dict_sm = corr_norms = None
    if need_corrbound:
        if force or not DEGREE_VECTORS_PATH.exists():
            log("[sm] computing CorrBound degree vectors (inter-relation statistics)")
            dict_sm, t = compute_degree_vectors(db_path)
            timings["degree_vectors_s"] = t
            with open(DEGREE_VECTORS_PATH, "wb") as f:
                pickle.dump(dict_sm, f)
        else:
            with open(DEGREE_VECTORS_PATH, "rb") as f:
                dict_sm = pickle.load(f)
        if force or not CORR_NORMS_PATH.exists():
            log("[sm] computing CorrBound corr norms (intra-relation statistics)")
            corr_norms, t = compute_corr_norms(db_path)
            timings["corr_norms_s"] = t
            with open(CORR_NORMS_PATH, "w") as f:
                json.dump(corr_norms, f)
        else:
            with open(CORR_NORMS_PATH) as f:
                corr_norms = json.load(f)

    return {"statistics": statistics, "dict_sm": dict_sm, "corr_norms": corr_norms, "timings": timings}


def sizes_report(statistics: dict | None = None, dict_sm: dict | None = None) -> dict:
    """Sizes of the SM statistics on disk and in memory (bytes and decimal MB)."""
    mb = lambda b: None if b is None else round(b / 1e6, 4)  # noqa: E731
    fsize = lambda p: os.path.getsize(p) if Path(p).exists() else None  # noqa: E731
    rep: dict = {
        "files": {
            "lpbound_stats_pkl": {"path": str(STATS_PKL_PATH.relative_to(CorrBoundPaths.PROJ_ROOT_DIR)),
                                  "bytes": fsize(STATS_PKL_PATH)},
            "degree_vectors_pkl": {"path": str(DEGREE_VECTORS_PATH.relative_to(CorrBoundPaths.PROJ_ROOT_DIR)),
                                   "bytes": fsize(DEGREE_VECTORS_PATH)},
            "corr_norms_json": {"path": str(CORR_NORMS_PATH.relative_to(CorrBoundPaths.PROJ_ROOT_DIR)),
                                "bytes": fsize(CORR_NORMS_PATH)},
        }
    }
    for v in rep["files"].values():
        v["mb"] = mb(v["bytes"])
    if statistics is not None:
        n_floats = 0

        def count(o):
            nonlocal n_floats
            if isinstance(o, dict):
                for x in o.values():
                    count(x)
            else:
                n_floats += 1

        count(statistics)
        rep["lpbound_stats_values"] = n_floats
        rep["lpbound_stats_float64_bytes"] = 8 * n_floats
    if dict_sm is not None:
        X = dict_sm["X_A"]
        rep["degree_vectors"] = {
            "shape": list(X.shape), "nnz": int(X.nnz), "data_dtype": str(X.data.dtype),
            "max_degree": int(X.max()),
            "csr_bytes_as_stored": csr_nbytes(X),
            "csr_bytes_uint8_data": csr_nbytes(X, 1),
            "csr_mb_as_stored": mb(csr_nbytes(X)),
            "csr_mb_uint8_data": mb(csr_nbytes(X, 1)),
        }
    return rep
