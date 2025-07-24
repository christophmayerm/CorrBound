from datetime import datetime
from duckdb import DuckDBPyConnection

from corrbound.acyclic.join_graph.predicate import EqualityPredicate, InequalityPredicate
from corrbound.acyclic.join_graph.vertex import Vertex
from corrbound.acyclic.stat_fetcher.vertex_local_pred_stats import compute_range_id

from corrbound.utils.sql_execution import table_exists


def _get_bucket_boundaries(
    con: DuckDBPyConnection, range_table_name: str, bucket_id: int, value_type: str
) -> tuple[int | float | str, int | float | str]:
    sql = f"""
    SELECT lower_bound, upper_bound
    FROM {range_table_name}
    WHERE bucket_id = {bucket_id}
    LIMIT 1
    """
    res: tuple[int | float | str, int | float | str] | None = con.execute(sql).fetchone()
    assert res is not None

    if value_type == "date":
        # convert datetime.datetime to unix timestamp
        res = (
            res[0].timestamp() if isinstance(res[0], datetime) else res[0],
            res[1].timestamp() if isinstance(res[1], datetime) else res[1],
        )
    return res


def get_precomp_ineq_pred_sql(
    con: DuckDBPyConnection,
    predicate: InequalityPredicate,
    vertex: Vertex,
) -> str | None:
    """
    Get the sql for the predicate using the precomputed statistics.
    This serves the same purpose as the vertex.to_sql() method, but using the precomputed statistics.
    """
    assert predicate.range_id is not None
    bucket_id = predicate.range_id
    range_table_name = f"{vertex.relation_name}_{predicate.col_id}_histogram"
    # get the bucket boundaries
    lower_bound, upper_bound = _get_bucket_boundaries(con, range_table_name, bucket_id, predicate.value_type)
    # print(f"{predicate.to_sql('')} is covered by ({lower_bound}, {upper_bound})")

    # create the predicate
    predicate = InequalityPredicate(predicate.col_id, predicate.value_type, lower_bound, upper_bound, True, True)
    sql = predicate.to_sql(f"{vertex.alias}")
    return sql


def get_precomp_eq_pred_sql(
    con: DuckDBPyConnection,
    predicate: EqualityPredicate,
    vertex: Vertex,
) -> str | None:

    mcv_id = predicate.mcv_id
    if mcv_id is not None:
        return predicate.to_sql(f"{vertex.alias}")
    else:
        # not an mcv, we should use a bucket in the histogram
        # find the smallest bucket that contains the predicate value

        # first need to check whether there is a histogram for this column
        range_table_name = f"{vertex.relation_name}_{predicate.col_id}_histogram"
        if not table_exists(con, range_table_name):
            print(f"No histogram for {predicate.col_id} in {vertex.relation_name}")
            return None

        # create a inequality predicate that simulates the pred value
        simulated_predicate = InequalityPredicate(
            predicate.col_id, predicate.value_type, predicate.value, predicate.value, True, True
        )
        range_table_name = f"{vertex.relation_name}_{predicate.col_id}_histogram"

        bucket_id = compute_range_id(con, range_table_name, simulated_predicate)
        assert bucket_id is not None
        # get the bucket boundaries
        lower_bound, upper_bound = _get_bucket_boundaries(con, range_table_name, bucket_id, predicate.value_type)
        print(f"NON-MCV! {predicate.to_sql('')} is covered by ({lower_bound}, {upper_bound})")

        # create the predicate
        this_predicate = InequalityPredicate(
            predicate.col_id, predicate.value_type, lower_bound, upper_bound, True, True
        )
        sql = this_predicate.to_sql(f"{vertex.alias}")
        return sql
