"""In-memory index of the intra-relation correlation norms (table `corr_norms`).

Drop-in replacement for `corrbound.join_corr.sql_corr_norms_fetcher.fetch_corr_norms`
(same arguments except the connection, same CorrStats result, bit-identical values): the
`corr_norms` table (STATS: 21,932 rows, JOBlight: 0) is read ONCE into Python dicts, and a
query's lookup evaluates exactly the WHERE/OR conditions of `_produce_corr_norms_sql`
(string equality, `pred_value_id = id`, `pk_relation_name IS NULL`, NOPRED without a
pk condition) followed by the column-wise MIN that ignores NULLs (DuckDB `MIN`; all-NULL or
no matching row -> None). The table contains no NaN (checked at load), so Python `min`
over floats equals DuckDB's MIN.

    idx = CorrNormIndex(duckdb_con, max_p=10)
    corr = idx.fetch(join_graph)          # == fetch_corr_norms(con, join_graph, 10)

Used by the optimized path (scripts/run_estimation_optimized.py) instead of the ~2-6 ms of
DuckDB point queries per STATS query; parity is checked there on every query.
"""
from __future__ import annotations

import itertools
import math


class CorrNormIndex:
    def __init__(self, con, max_p: int = 10):
        self.max_p = max_p
        cols = [f"corr_{p}_{q}" for p in range(1, max_p + 1) for q in range(1, max_p + 1)]
        self.pq = [(p, q) for p in range(1, max_p + 1) for q in range(1, max_p + 1)]
        exists = con.execute("SELECT COUNT(*) FROM information_schema.tables WHERE table_name = 'corr_norms'").fetchone()[0]
        rows = con.execute(
            "SELECT relation_name, join_var1_name, join_var2_name, aggregator_name, pred_col_name, "
            "pk_relation_name, fk_join_var_name, pk_join_var_name, pred_value_id, " + ", ".join(cols) +
            " FROM corr_norms").fetchall() if exists else []
        self.n_rows = len(rows)
        self.groups: dict = {}
        for r in rows:
            rel, j1, j2, agg, pc, pkr, fk, pk, vid = r[:9]
            vals = tuple(r[9:])
            if any(isinstance(x, float) and math.isnan(x) for x in vals):
                raise ValueError("corr_norms contains NaN: DuckDB MIN semantics differ from Python min; "
                                 "use fetch_corr_norms")
            G = self.groups.setdefault((rel, j1, j2), ({}, {}, {}, {}, []))
            loc, loc_any, fkpk, fkpk_any, nopred = G
            if agg == "NOPRED":                                     # (aggregator_name = 'NOPRED')
                nopred.append(vals)
            if pkr is None:                                         # pk_relation_name IS NULL AND ...
                if vid is not None:
                    loc.setdefault((agg, pc, vid), []).append(vals)
                loc_any.setdefault((agg, pc), []).append(vals)
            else:                                                   # pk_relation_name = ... AND ...
                if vid is not None:
                    fkpk.setdefault((pkr, fk, pk, agg, pc, vid), []).append(vals)
                fkpk_any.setdefault((pkr, fk, pk, agg, pc), []).append(vals)

    def fetch(self, join_graph) -> dict:
        out = {}
        empty: list = []
        for v in join_graph.vertices.values():
            for jv1, jv2 in itertools.combinations(v.join_columns, 2):
                jv1, jv2 = sorted([jv1, jv2])
                G = self.groups.get((v.relation_name, jv1, jv2))
                matched: list = []
                if G is not None:
                    loc, loc_any, fkpk, fkpk_any, nopred = G
                    for p in v.equalities:
                        if p.mcv_id is not None:
                            matched += loc.get(("MCV", p.col_id, p.mcv_id), empty)
                        else:
                            matched += loc_any.get(("NONMCV", p.col_id), empty)
                    for p in v.inequalities:
                        if p.range_id is not None:
                            matched += loc.get(("RANGE", p.col_id, p.range_id), empty)
                    for pk_alias, fk, pk in v.pk_fk_info:
                        pv = join_graph.vertices[pk_alias]
                        pkr = pv.relation_name
                        for p in pv.equalities:
                            if p.mcv_id is not None:
                                matched += fkpk.get((pkr, fk, pk, "MCV", p.col_id, p.mcv_id), empty)
                            else:
                                matched += fkpk_any.get((pkr, fk, pk, "NONMCV", p.col_id), empty)
                        for p in pv.inequalities:
                            if p.range_id is not None:
                                matched += fkpk.get((pkr, fk, pk, "RANGE", p.col_id, p.range_id), empty)
                    matched += nopred
                if matched:
                    mins = [min((x for x in col if x is not None), default=None) for col in zip(*matched)]
                else:
                    mins = [None] * len(self.pq)
                pid1 = join_graph.join_pool_map[(v.alias, jv1)]
                pid2 = join_graph.join_pool_map[(v.alias, jv2)]
                out[(v.alias, pid1, pid2)] = [(p, q, m) for (p, q), m in zip(self.pq, mins)]
        return out


__all__ = ["CorrNormIndex"]
