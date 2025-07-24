import time
from duckdb import DuckDBPyConnection

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.join_graph.vertex import Vertex
from corrbound.utils.sql_execution import execute_fetchone_sql
from corrbound.utils.types import Stats


def _produce_predicate_norms_conditions(vertex: Vertex, join_graph: JoinGraph) -> list[str]:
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

    return predicate_conditions


def _produce_predicate_norms_sql(vertex: Vertex, join_column: str, max_p: int, join_graph: JoinGraph) -> str | None:
    """
    Generate SQL to fetch predicate norms for a vertex's join column.
    Returns the SQL string or None if there are no predicates.
    """
    predicate_conditions = _produce_predicate_norms_conditions(vertex, join_graph)

    select_clauses = (
        ["MIN(l0)", "MIN(l1)"] + [f"POWER(MIN(l{p}), 1.0/{p})" for p in range(2, max_p + 1)] + ["MIN(l_inf)"]
    )
    select_clause_str = ", ".join(select_clauses)

    sql = None
    if len(predicate_conditions) > 0:
        predicate_conditions_str = " OR ".join(predicate_conditions)
        sql = f"""-- equality norms for {vertex.relation_name}.{join_column}
                SELECT {select_clause_str} FROM norms 
                WHERE relation_name = '{vertex.relation_name}'
                AND join_var_name = '{join_column}'
                AND ({predicate_conditions_str})
                ;"""
    return sql


def fetch_predicate_norms(
    con: DuckDBPyConnection, join_graph: JoinGraph, max_p: int
) -> dict[tuple[str, str], list[float]]:
    """
    Fetch predicate norms for all join columns.
    Returns a dictionary mapping (alias, column) to norm values.
    """
    statistics: Stats = {}
    for v in join_graph.vertices.values():
        for join_column in v.join_columns:
            sql = _produce_predicate_norms_sql(v, join_column, max_p, join_graph)
            if sql is not None:
                # print(sql)
                norms = execute_fetchone_sql(con, sql)
                statistics[(v.alias, join_column)] = norms
            # if v.relation_name == "COMMENTS":
            #     print(f"norms for {v.relation_name}.{join_column}: {sql}")
    return statistics
