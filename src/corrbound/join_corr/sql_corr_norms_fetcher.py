import itertools
from duckdb import DuckDBPyConnection

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.join_graph.vertex import Vertex
from corrbound.acyclic.stat_generator.sql_utils import mcv_corr_norms_select_expressions
from corrbound.utils.sql_execution import execute_fetchone_sql
from corrbound.utils.types import CorrStats


def _produce_corr_norms_conditions(vertex: Vertex, join_graph: JoinGraph) -> list[str]:
    """
    Generate SQL conditions for predicate norms.
    Returns a list of SQL condition strings.
    """
    predicate_conditions: list[str] = []

    # Handle equality predicates
    for predicate in vertex.equalities:
        if predicate.mcv_id is not None:
            predicate_conditions.append(
                f" (pk_relation_name IS NULL AND aggregator_name = 'MCV' AND pred_col_name = '{predicate.col_id}' AND pred_value_id = {predicate.mcv_id}) "
            )
        else:  # NON-MCV
            predicate_conditions.append(
                f" (pk_relation_name IS NULL AND aggregator_name = 'NONMCV' AND pred_col_name = '{predicate.col_id}') "
            )

    # Handle range predicates
    for predicate in vertex.inequalities:
        if predicate.range_id is not None:
            predicate_conditions.append(
                f" (pk_relation_name IS NULL AND aggregator_name = 'RANGE' AND pred_col_name = '{predicate.col_id}' AND pred_value_id = {predicate.range_id}) "
            )

    # Handle FKPK joins
    for pk_alias, fk, pk in vertex.pk_fk_info:
        pk_vertex: Vertex = join_graph.vertices[pk_alias]
        pk_relation: str = pk_vertex.relation_name

        for predicate in pk_vertex.equalities:
            if predicate.mcv_id is not None:
                predicate_conditions.append(
                    f" (pk_relation_name = '{pk_relation}' AND fk_join_var_name = '{fk}' AND pk_join_var_name = '{pk}' AND aggregator_name = 'MCV' AND pred_col_name = '{predicate.col_id}' AND pred_value_id = {predicate.mcv_id}) "
                )
            else:  # NON-MCV
                predicate_conditions.append(
                    f" (pk_relation_name = '{pk_relation}' AND fk_join_var_name = '{fk}' AND pk_join_var_name = '{pk}' AND aggregator_name = 'NONMCV' AND pred_col_name = '{predicate.col_id}') "
                )

        for predicate in pk_vertex.inequalities:
            if predicate.range_id is not None:
                predicate_conditions.append(
                    f" (pk_relation_name = '{pk_relation}' AND fk_join_var_name = '{fk}' AND pk_join_var_name = '{pk}' AND aggregator_name = 'RANGE' AND pred_col_name = '{predicate.col_id}' AND pred_value_id = {predicate.range_id}) "
                )

    # Handle no predicate case
    predicate_conditions.append(" (aggregator_name = 'NOPRED') ")

    return predicate_conditions


def _produce_corr_norms_sql(vertex: Vertex, jv1: str, jv2: str, max_p: int, join_graph: JoinGraph) -> str:
    """
    Generate SQL to fetch predicate norms for a vertex's join column.
    Returns the SQL string or None if there are no predicates.
    """
    predicate_conditions = _produce_corr_norms_conditions(vertex, join_graph)

    select_clause_str = ", ".join(mcv_corr_norms_select_expressions(max_p=max_p, is_max=False))

    assert len(predicate_conditions) > 0
    predicate_conditions_str = " OR ".join(predicate_conditions)
    sql = f"""-- equality corr_norms for {vertex.relation_name}.{jv1} and {vertex.relation_name}.{jv2}
            SELECT {select_clause_str} FROM corr_norms 
            WHERE relation_name = '{vertex.relation_name}'
            AND join_var1_name = '{jv1}'
            AND join_var2_name = '{jv2}'
            AND ({predicate_conditions_str})
            ;"""
    return sql


def fetch_corr_norms(con: DuckDBPyConnection, join_graph: JoinGraph, max_p: int) -> CorrStats:
    """
    Fetch predicate norms for all join columns.
    Returns a dictionary mapping (alias, column) to norm values.
    """
    statistics: CorrStats = {}
    for v in join_graph.vertices.values():
        for jv1, jv2 in itertools.combinations(v.join_columns, 2):
            jv1, jv2 = sorted([jv1, jv2])

            sql = _produce_corr_norms_sql(v, jv1, jv2, max_p, join_graph)
            norms = execute_fetchone_sql(con, sql)
            index_norms: list[tuple[int, int, float]] = []
            i = 0
            for p in range(1, max_p + 1):
                for q in range(1, max_p + 1):
                    index_norms.append((p, q, norms[i]))
                    i += 1
            join_pool_id1 = join_graph.join_pool_map[(v.alias, jv1)]
            join_pool_id2 = join_graph.join_pool_map[(v.alias, jv2)]
            statistics[(v.alias, join_pool_id1, join_pool_id2)] = index_norms

    return statistics
