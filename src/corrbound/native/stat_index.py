"""In-memory statistics index: a DuckDB-free Python re-implementation of CorrBound's
per-query stat/idx fetch (norms + *_mcv + *_histogram lookups).

It is the Python reference of
the native C resolver (statidx.c + native.c) and is what `export_blob.load_blob`
reconstructs from a stat_index.bin blob. `fetch_statistics_native_main` is the twin of
the shipped `corrbound.acyclic.stat_fetcher.main._fetch_statistics`.

Reproduced query shapes (see acyclic/stat_fetcher/*.py):
  1. mcv_id      : SELECT mcv_id FROM {rel}_{col}_mcv WHERE {col} = v
  2. range_id    : first histogram bucket (by bucket_id) covering [L,R]
  3. most-select : norms rows matching a predicate OR-set, ORDER BY l1 ASC
  4. pred MIN-agg: column-wise MIN(l_p) over matched rows, then ^(1/p)
  5/6. base norms: NOPRED row, max pred_value_id / min pred_value_id >= X

DATE/TIMESTAMP values are handled as wall-clock epoch seconds (the TIMESTAMP read as
UTC), exactly like the blob and the C parser (see blob_format.py).
"""
from __future__ import annotations

import calendar
import datetime as _dt
import math
import numpy as np
from duckdb import DuckDBPyConnection

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.join_graph.vertex import Vertex

# norms value columns, in table order: l0,l1,l2..l10,l_inf  (12 for p_max=10)
_RAW_COLS = ["l0", "l1", "l2", "l3", "l4", "l5", "l6", "l7", "l8", "l9", "l10", "l_inf"]
_N_RAW = len(_RAW_COLS)


def raw_cols_for_p_max(p_max: int) -> list[str]:
    """The norms value columns the DuckDB SELECT reads for this p_max:
    l0, l1, l2..l{p_max}, l_inf  (length p_max + 2)."""
    return ["l0"] + [f"l{p}" for p in range(1, p_max + 1)] + ["l_inf"]


def norms_raw_cols(con: DuckDBPyConnection) -> list[str]:
    """Discover the value columns of the `norms` table, in table order."""
    rows = con.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_name = 'norms' AND table_catalog = current_database() "
        "ORDER BY ordinal_position"
    ).fetchall()
    names = [r[0] for r in rows]
    cols = [c for c in names
            if c == "l_inf" or (c.startswith("l") and c[1:].isdigit())]
    # l0, l1, ... in numeric order, l_inf last (table order already is, but
    # do not depend on it)
    nums = sorted((int(c[1:]) for c in cols if c != "l_inf"))
    return [f"l{n}" for n in nums] + (["l_inf"] if "l_inf" in cols else [])


def _pow_transform(raw: np.ndarray, max_p: int, n_raw: int = _N_RAW) -> list:
    """Mirror the SELECT: [l0, l1, POWER(l_p,1/p) for p=2..max_p, l_inf].
    raw is a length-n_raw float array; NaN (SQL NULL) -> None."""
    out: list = []
    for i in range(n_raw):
        v = raw[i]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            out.append(None)
            continue
        # column index i == l{i} for i in 0..10 ; index 11 == l_inf
        if 2 <= i <= max_p:
            out.append(float(v) ** (1.0 / i))
        else:
            out.append(float(v))
    return out


import bisect


def _wall(v):
    """TIMESTAMP/DATE -> wall-clock epoch seconds (read as UTC); other values unchanged."""
    if isinstance(v, _dt.datetime):
        return calendar.timegm(v.timetuple())
    if isinstance(v, _dt.date):
        return calendar.timegm(v.timetuple())
    return v


class _Block:
    """The norms rows for one (relation_name, join_var_name), with hash indexes.

    Every DuckDB norms query over this (rel,jv) becomes O(#predicates) dict hits
    instead of an O(block-size) scan. This is the exact structure the C port mmaps:
      own_kv     : (agg, pred_col, pvid) -> [row]     for own MCV/RANGE (pk_rel NULL)
      own_nonmcv : pred_col -> [row]                  for own NONMCV
      pkfk_kv    : (pk_rel,fk,pk,agg,pred_col,pvid) -> [row]   PK-FK MCV/RANGE
      pkfk_nonmcv: (pk_rel,fk,pk,pred_col) -> [row]           PK-FK NONMCV
      nopred     : (pvid-sorted rows) for base full/safe norms
    """
    __slots__ = ("agg", "pred_col", "pvid", "raw", "n",
                 "own_kv", "own_nonmcv", "pkfk_kv", "pkfk_nonmcv",
                 "nopred_pvid", "nopred_row", "base_full_row")

    def __init__(self, agg, pred_col, pk_rel, fk, pk, pvid, raw):
        self.agg = agg          # object array of aggregator_name (for msp emission)
        self.pred_col = pred_col  # object array of pred_col_name ('' if null)
        self.pvid = pvid        # float64 array (NaN if null)
        self.raw = raw          # (n, _N_RAW) float64
        self.n = len(agg)
        # --- build hash indexes ---
        self.own_kv: dict = {}
        self.own_nonmcv: dict = {}
        self.pkfk_kv: dict = {}
        self.pkfk_nonmcv: dict = {}
        nopred: list[tuple[float, int]] = []
        for i in range(self.n):
            a = agg[i]; pc = pred_col[i]; pr = pk_rel[i]
            pv = pvid[i]
            pvi = None if math.isnan(pv) else int(pv)
            if pr == "":  # own predicate (pk_relation_name IS NULL)
                if a == "MCV":
                    self.own_kv.setdefault(("MCV", pc, pvi), []).append(i)
                elif a == "RANGE":
                    self.own_kv.setdefault(("RANGE", pc, pvi), []).append(i)
                elif a == "NONMCV":
                    self.own_nonmcv.setdefault(pc, []).append(i)
                elif a == "NOPRED":
                    if not math.isnan(pv):
                        nopred.append((pv, i))
            else:  # PK-FK propagated
                f = fk[i]; k = pk[i]
                if a == "MCV":
                    self.pkfk_kv.setdefault((pr, f, k, "MCV", pc, pvi), []).append(i)
                elif a == "RANGE":
                    self.pkfk_kv.setdefault((pr, f, k, "RANGE", pc, pvi), []).append(i)
                elif a == "NONMCV":
                    self.pkfk_nonmcv.setdefault((pr, f, k, pc), []).append(i)
        nopred.sort()
        self.nopred_pvid = [p for p, _ in nopred]
        self.nopred_row = [r for _, r in nopred]
        self.base_full_row = self.nopred_row[-1] if nopred else None  # max pvid


class StatIndex:
    """Load norms/mcv/histogram once; serve the DuckDB stat lookups in-memory.

    If ``con`` is None the object is left empty (norm_blocks/mcv/hist unset) so a
    blob reader can populate it; otherwise it loads from the DuckDB connection.

    Parameters
    ----------
    p_max
        Pins the norm-vector width to ``raw_cols_for_p_max(p_max)`` -- exactly
        the columns the DuckDB SELECT reads for that p_max.  ``None``
        (default) discovers the width from the ``norms`` table, which for a
        p_max=10 catalogue reproduces the historical ``_RAW_COLS``.
    raw_cols
        Explicit column list; wins over ``p_max``.
    """

    def __init__(self, con: DuckDBPyConnection | None = None,
                 p_max: int | None = None,
                 raw_cols: list[str] | None = None):
        # memo caches for the value-INDEPENDENT base norms (pure fns of their
        # args): base_full = f(rel,jv,p_max); base_safe = f(rel,jv,prefix,p_max).
        # These are identical across every query, so we compute the ~pow() work
        # once instead of ~2/3 of the per-query pow_transform calls.
        self._bf_cache: dict = {}
        self._bs_cache: dict = {}
        if raw_cols is None and p_max is not None:
            raw_cols = raw_cols_for_p_max(p_max)
        if con is None:
            self.raw_cols = list(raw_cols) if raw_cols else list(_RAW_COLS)
            self.n_raw = len(self.raw_cols)
            self.p_max = self.n_raw - 2
            self.norm_blocks = {}
            self.mcv = {}
            self.hist = {}
            return
        if raw_cols is None:
            raw_cols = norms_raw_cols(con) or list(_RAW_COLS)
        self.raw_cols = list(raw_cols)
        self.n_raw = len(self.raw_cols)
        self.p_max = self.n_raw - 2
        self._load_norms(con)
        self._load_mcv(con)
        self._load_histograms(con)

    # ---------------------------------------------------------------- loading
    def _load_norms(self, con: DuckDBPyConnection) -> None:
        cols = "relation_name, join_var_name, aggregator_name, pred_col_name, " \
               "pk_relation_name, fk_join_var_name, pk_join_var_name, pred_value_id, " \
               + ", ".join(self.raw_cols)
        rows = con.execute(f"SELECT {cols} FROM norms").fetchall()
        groups: dict[tuple[str, str], list] = {}
        for r in rows:
            groups.setdefault((r[0], r[1]), []).append(r)
        self.norm_blocks: dict[tuple[str, str], _Block] = {}
        for key, rs in groups.items():
            n = len(rs)
            agg = np.empty(n, dtype=object)
            pred_col = np.empty(n, dtype=object)
            pk_rel = np.empty(n, dtype=object)
            fk = np.empty(n, dtype=object)
            pk = np.empty(n, dtype=object)
            pvid = np.empty(n, dtype=np.float64)
            raw = np.empty((n, self.n_raw), dtype=np.float64)
            for i, r in enumerate(rs):
                agg[i] = r[2]
                pred_col[i] = r[3] if r[3] is not None else ""
                pk_rel[i] = r[4] if r[4] is not None else ""
                fk[i] = r[5] if r[5] is not None else ""
                pk[i] = r[6] if r[6] is not None else ""
                pvid[i] = r[7] if r[7] is not None else math.nan
                for j in range(self.n_raw):
                    v = r[8 + j]
                    raw[i, j] = v if v is not None else math.nan
            self.norm_blocks[key] = _Block(agg, pred_col, pk_rel, fk, pk, pvid, raw)

    def _catalog_tables(self, con: DuckDBPyConnection, suffix: str) -> list[str]:
        """Table names ending in *suffix* in the CURRENT database only.

        The catalog filter matters once another database is ATTACHed, which
        would otherwise duplicate or shadow names.
        """
        return [r[0] for r in con.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_name LIKE ? AND table_catalog = current_database()",
            [f"%{suffix}"]).fetchall()]

    def _load_mcv(self, con: DuckDBPyConnection) -> None:
        # {(RELATION, COL) -> {value: mcv_id}}. Table name = {REL}_{COL}_mcv,
        # columns positional: [mcv_id, value, (freq)].  COL == predicate.col_id.
        self.mcv: dict[str, dict] = {}
        for tn in self._catalog_tables(con, "_mcv"):
            base = tn[:-4]  # strip '_mcv'
            data = con.execute(f'SELECT * FROM "{tn}"').fetchall()
            m: dict = {}
            for row in data:
                mcv_id = row[0]
                value = _wall(row[1])
                m[value] = mcv_id
            # split base into (RELATION, COL): the mcv table is {REL}_{COL}_mcv but
            # both contain underscores. We resolve by matching against known blocks'
            # relation names; fall back stored under the full base too.
            self.mcv[base] = m  # keyed by the raw base; resolved in mcv_id()
        # DuckDB identifiers are case-insensitive, Python dict keys are not, so
        # keep an upper-cased alias map for the lookup fallback (the parser
        # upper-cases relation/column names).
        self._mcv_ci = {k.upper(): v for k, v in self.mcv.items()}

    def _load_histograms(self, con: DuckDBPyConnection) -> None:
        # {base -> list of (bucket_id, lower, upper)} sorted by bucket_id
        self.hist: dict[str, list] = {}
        for tn in self._catalog_tables(con, "_histogram"):
            base = tn[:-10]  # strip '_histogram'
            data = con.execute(
                f'SELECT bucket_id, lower_bound, upper_bound FROM "{tn}" '
                f'ORDER BY bucket_id ASC'
            ).fetchall()
            self.hist[base] = [(int(b), _wall(lo), _wall(up)) for (b, lo, up) in data]
        self._hist_ci = {k.upper(): v for k, v in self.hist.items()}

    # ---------------------------------------------------------------- lookups
    def mcv_id(self, relation_name: str, col_id: str, value) -> int | None:
        base = f"{relation_name}_{col_id}"
        m = self.mcv.get(base)
        if m is None:
            m = getattr(self, "_mcv_ci", {}).get(base.upper())
        if m is None:
            return None
        r = m.get(value)
        return int(r) if r is not None else None

    def range_id(self, relation_name: str, predicate) -> int | None:
        """Reproduce compute_range_id: first bucket (min bucket_id) covering the
        predicate's [left,right] (inclusive flags are NOT used in selection)."""
        base = f"{relation_name}_{predicate.col_id}"
        buckets = self.hist.get(base)
        if buckets is None:
            buckets = getattr(self, "_hist_ci", {}).get(base.upper())
        if buckets is None:
            return None
        lv = predicate.left_value
        rv = predicate.right_value
        if getattr(predicate, "value_type", None) == "date":
            # parser stores the LOCAL epoch; DuckDB compares the wall clock
            lv = None if lv is None else _wall(_dt.datetime.fromtimestamp(lv))
            rv = None if rv is None else _wall(_dt.datetime.fromtimestamp(rv))
        best = None
        for (bid, lo, up) in buckets:
            if lv is not None:
                left_ok = (lo is None) or (lo <= lv)
            else:
                left_ok = (lo is None)
            if rv is not None:
                right_ok = (up is None) or (up >= rv)
            else:
                right_ok = (up is None)
            if left_ok and right_ok:
                if best is None or bid < best:
                    best = bid
        return best

    # ---- norms-block row gathering via hash indexes (mirrors _produce_*_conditions) ----
    @staticmethod
    def _own_rows(block: _Block, vertex: Vertex) -> list[int]:
        rows: list[int] = []
        for p in vertex.equalities:
            if p.mcv_id is not None:
                rows += block.own_kv.get(("MCV", p.col_id, p.mcv_id), ())
            else:
                rows += block.own_nonmcv.get(p.col_id, ())
        for p in vertex.inequalities:
            if p.range_id is not None:
                rows += block.own_kv.get(("RANGE", p.col_id, p.range_id), ())
        return rows

    @staticmethod
    def _pkfk_rows(block: _Block, vertex: Vertex, jg: JoinGraph) -> list[int]:
        rows: list[int] = []
        for pk_alias, fk, pk in vertex.pk_fk_info:
            pk_vertex = jg.vertices[pk_alias]
            pr = pk_vertex.relation_name
            for p in pk_vertex.equalities:
                if p.mcv_id is not None:
                    rows += block.pkfk_kv.get((pr, fk, pk, "MCV", p.col_id, p.mcv_id), ())
                else:
                    rows += block.pkfk_nonmcv.get((pr, fk, pk, p.col_id), ())
            for p in pk_vertex.inequalities:
                if p.range_id is not None:
                    rows += block.pkfk_kv.get((pr, fk, pk, "RANGE", p.col_id, p.range_id), ())
        return rows

    @staticmethod
    def _has_conds(vertex: Vertex, jg: JoinGraph) -> bool:
        if vertex.equalities:
            return True
        if any(p.range_id is not None for p in vertex.inequalities):
            return True
        for pk_alias, _fk, _pk in vertex.pk_fk_info:
            pv = jg.vertices[pk_alias]
            if pv.equalities:
                return True
            if any(p.range_id is not None for p in pv.inequalities):
                return True
        return False

    # ------- the 5 accessors that fetch_statistics_native calls ---------
    def compute_predicate_ids(self, jg: JoinGraph) -> None:
        for v in jg.vertices.values():
            for p in v.equalities:
                mid = self.mcv_id(v.relation_name, p.col_id, p.value)
                if mid is not None:
                    p.set_mcv_id(mid)
            for p in v.inequalities:
                bid = self.range_id(v.relation_name, p)
                if bid is not None:
                    p.set_range_id(bid)

    def compute_predicate_selectivities(self, jg: JoinGraph) -> None:
        for v in jg.vertices.values():
            if not (v.equalities or any(p.range_id is not None for p in v.inequalities)):
                continue
            for join_column in v.join_columns:
                block = self.norm_blocks.get((v.relation_name, join_column))
                if block is None:
                    continue
                rows = set(self._own_rows(block, v))
                if not rows:
                    continue
                # ORDER BY l1 ASC (stable tiebreak on row idx == DuckDB nonzero order)
                for i in sorted(rows, key=lambda r: (block.raw[r, 1], r)):
                    pv = block.pvid[i]
                    bucket_id = None if math.isnan(pv) else int(pv)
                    v.add_most_selective_predicate(join_column, block.agg[i], block.pred_col[i], bucket_id)

    def predicate_norms_row(self, v: Vertex, join_column: str, jg: JoinGraph, max_p: int):
        if not self._has_conds(v, jg):
            return None
        block = self.norm_blocks.get((v.relation_name, join_column))
        if block is None:
            return [None] * self.n_raw
        rows = self._own_rows(block, v) + self._pkfk_rows(block, v, jg)
        if not rows:
            return [None] * self.n_raw  # SQL MIN over empty -> all NULL
        rows = list(set(rows))
        with np.errstate(all="ignore"):
            raw_min = np.nanmin(block.raw[rows], axis=0)  # MIN ignores NULLs
        return _pow_transform(raw_min, max_p, self.n_raw)

    def base_full_norms(self, relation_name: str, join_column: str, max_p: int):
        """NOPRED row with max pred_value_id (ORDER BY pred_value_id DESC LIMIT 1).
        Value-independent -> memoized by (rel, jv, p_max)."""
        ck = (relation_name, join_column, max_p)
        hit = self._bf_cache.get(ck, 0)
        if hit != 0:
            return hit
        block = self.norm_blocks.get((relation_name, join_column))
        res = None if (block is None or block.base_full_row is None) \
            else _pow_transform(block.raw[block.base_full_row], max_p, self.n_raw)
        self._bf_cache[ck] = res
        return res

    def base_safe_norms(self, relation_name: str, join_column: str, prefix_value, max_p: int):
        """NOPRED row: if prefix!=-1, pred_value_id >= prefix; min pred_value_id (ASC LIMIT 1).
        Pure fn of (rel, jv, prefix, p_max) -> memoized."""
        ck = (relation_name, join_column, prefix_value, max_p)
        hit = self._bs_cache.get(ck, 0)
        if hit != 0:
            return hit
        block = self.norm_blocks.get((relation_name, join_column))
        if block is None or not block.nopred_row:
            self._bs_cache[ck] = None
            return None
        if prefix_value == -1:
            i = block.nopred_row[0]  # min pvid
        else:
            pos = bisect.bisect_left(block.nopred_pvid, prefix_value)
            if pos >= len(block.nopred_row):
                self._bs_cache[ck] = None
                return None
            i = block.nopred_row[pos]
        res = _pow_transform(block.raw[i], max_p, self.n_raw)
        self._bs_cache[ck] = res
        return res


# ---------------------------------------------------------------------------
def fetch_statistics_native_main(idx: StatIndex, p_max: int, jg: JoinGraph) -> dict[tuple[str, str], list[float]]:
    """In-memory twin of ``corrbound.acyclic.stat_fetcher.main._fetch_statistics``
    (the fetcher of the Python path): same four steps, same order, same Python
    ``int()``/``min()`` semantics (raises where the DuckDB path raises)."""
    # 1. MCV/range ids + most selective predicates
    idx.compute_predicate_ids(jg)
    idx.compute_predicate_selectivities(jg)

    # 2. predicate norms (MIN over the matched OR-set), only where predicates exist
    statistics: dict[tuple[str, str], list] = {}
    for v in jg.vertices.values():
        for join_column in v.join_columns:
            row = idx.predicate_norms_row(v, join_column, jg, p_max)
            if row is not None:
                statistics[(v.alias, join_column)] = row

    # 3.-4. domain sizes + base norms
    domain_sizes_and_base_norms_native(idx, jg, statistics, p_max)
    return statistics


def domain_sizes_and_base_norms_native(idx: StatIndex, jg: JoinGraph,
                                       statistics: dict, p_max: int) -> dict:
    """Steps 3-4 of ``_fetch_statistics`` (join-pool domain sizes, base norms), in memory."""
    # 3. join pool domain sizes: min over the pool of the predicate l0 AND the
    #    NOPRED (max pred_value_id) l0 of every member column
    for pool_id in set(jg.join_pool_map.values()):
        ndv: list[int] = []
        for alias, col in jg.join_pool_map:
            if jg.join_pool_map[(alias, col)] != pool_id:
                continue
            if (alias, col) in statistics:
                ndv.append(int(statistics[(alias, col)][0]))
        for v in jg.vertices.values():
            for join_column in v.join_columns:
                if jg.join_pool_map[(v.alias, join_column)] != pool_id:
                    continue
                base = idx.base_full_norms(v.relation_name, join_column, p_max)
                assert base is not None and len(base) > 0
                ndv.append(int(base[0]))
        jg.join_pool_domain_size[pool_id] = min(ndv) if ndv else -1

    # 4. base norms: NOPRED row with min pred_value_id >= domain size, min'd
    #    elementwise against the predicate norms
    for v in jg.vertices.values():
        for join_column in v.join_columns:
            pool_id = jg.join_pool_map[(v.alias, join_column)]
            prefix_value = jg.join_pool_domain_size[pool_id]
            norms = idx.base_safe_norms(v.relation_name, join_column,
                                        prefix_value, p_max)
            assert norms is not None and len(norms) > 0
            pred_norms = statistics.get((v.alias, join_column), None)
            result_norms: list[float] = []
            for i in range(len(norms)):
                if pred_norms is not None and i < len(pred_norms):
                    result_norms.append(min(norms[i], pred_norms[i]))
                else:
                    result_norms.append(norms[i])
            statistics[(v.alias, join_column)] = result_norms

    return statistics


