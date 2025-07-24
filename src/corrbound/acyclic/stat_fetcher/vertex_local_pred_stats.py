from duckdb import DuckDBPyConnection

from corrbound.acyclic.join_graph.predicate import InequalityPredicate
from corrbound.acyclic.join_graph.vertex import Vertex
from corrbound.acyclic.join_graph.join_graph import JoinGraph


def compute_predicate_selectivities(con: DuckDBPyConnection, join_graph: JoinGraph) -> None:
    """
    Compute selectivities for all predicates in the join graph.
    """
    for v in join_graph.vertices.values():
        _compute_predicate_selectivities_for_vertex(con, v, join_graph)


def _compute_predicate_selectivities_for_vertex(con: DuckDBPyConnection, vertex: Vertex, join_graph: JoinGraph) -> None:
    """
    Compute selectivities for all predicates in a vertex.
    """
    for join_column in vertex.join_columns:
        sql = _produce_most_selective_predicate_sql(vertex, join_column, join_graph)
        if sql is None:
            continue

        most_selective_predicates = con.execute(sql).fetchall()

        for most_selective_predicate in most_selective_predicates:
            aggregator_name, pred_col, bucket_id = most_selective_predicate

            vertex.add_most_selective_predicate(join_column, aggregator_name, pred_col, bucket_id)


def _produce_most_selective_predicate_sql(vertex: Vertex, join_var_name: str, join_graph: JoinGraph) -> str | None:
    """
    Generate SQL to fetch the most selective predicate for a vertex's join column.
    Returns the SQL string or None if there are no predicates.
    """
    predicate_conditions = _produce_most_selective_predicate_sql_conditions(vertex, join_graph)

    if len(predicate_conditions) == 0:
        return None

    predicate_conditions_str = " OR ".join(predicate_conditions)
    sql = f"""-- most selective predicate for {vertex.relation_name}.{join_var_name}
            SELECT 
                aggregator_name,
                pred_col_name AS attribute,
                pred_value_id AS bucket_id
            FROM 
                norms
            WHERE 
                relation_name = '{vertex.relation_name}' 
                AND join_var_name = '{join_var_name}'
                AND ({predicate_conditions_str})
            ORDER BY l1 ASC
            ;"""
    return sql


def _produce_most_selective_predicate_sql_conditions(vertex: Vertex, join_graph: JoinGraph) -> list[str]:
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

    return predicate_conditions


def compute_predicate_ids(con: DuckDBPyConnection, join_graph: JoinGraph) -> None:
    """
    Compute MCV and range IDs for all vertices in the join graph.
    This function modifies the vertices by setting MCVs and range IDs.
    """
    for v in join_graph.vertices.values():
        _compute_mcv_ids(con, v)
        _compute_range_ids(con, v)


def _compute_mcv_ids(con: DuckDBPyConnection, vertex: Vertex) -> None:
    """
    Compute MCV IDs for equality predicates in a vertex.
    This function modifies the vertex's predicates by setting their mcv_id.
    """
    for predicate in vertex.equalities:
        mcv_table_name = f"{vertex.relation_name}_{predicate.col_id}_mcv"

        # Handle different types
        if predicate.value_type == "int" or predicate.value_type == "date":
            sql = f"SELECT mcv_id FROM {mcv_table_name} WHERE {predicate.col_id} = {predicate.value}"
        elif predicate.value_type == "str":
            sql = f"SELECT mcv_id FROM {mcv_table_name} WHERE {predicate.col_id} = '{predicate.value}'"
        else:
            raise ValueError(f"Unsupported value type: {predicate.value_type}")

        # There might be no MCV for this predicate
        res: tuple[int] | None = con.execute(sql).fetchone()
        if res is not None:
            predicate_id = res[0]
            predicate.set_mcv_id(predicate_id)


def compute_range_id(con: DuckDBPyConnection, range_table_name: str, predicate: InequalityPredicate) -> int | None:
    """
    Compute the range ID for an inequality predicate.
    """

    # Find the bucket that covers the predicate's range
    left_value: str | int | float | None = predicate.left_value
    right_value: str | int | float | None = predicate.right_value

    if predicate.value_type == "int":
        left_value = f"{predicate.left_value}"
        right_value = f"{predicate.right_value}"
    elif predicate.value_type == "date":
        left_value = f"to_timestamp({predicate.left_value})::TIMESTAMP"
        right_value = f"to_timestamp({predicate.right_value})::TIMESTAMP"
    elif predicate.value_type == "str":
        left_value = f"'{predicate.left_value}'"
        right_value = f"'{predicate.right_value}'"
    else:
        raise ValueError(f"Unsupported value type: {predicate.value_type}")

    conditions: list[str] = []
    if predicate.left_value is not None:
        conditions.append(f"(lower_bound IS NULL OR lower_bound <= {left_value})")
    else:
        conditions.append("(lower_bound IS NULL)")

    if predicate.right_value is not None:
        conditions.append(f"(upper_bound IS NULL OR upper_bound >= {right_value})")
    else:
        conditions.append("(upper_bound IS NULL)")

    conditions_str = " AND ".join(conditions)

    sql = f"""SELECT bucket_id FROM {range_table_name} 
    WHERE {conditions_str}
    ORDER BY bucket_id ASC
    LIMIT 1
    """

    res: tuple[int] | None = con.execute(sql).fetchone()
    if res is not None:
        bucket_id = res[0]
        return bucket_id
    else:
        return None


def _compute_range_ids(con: DuckDBPyConnection, vertex: Vertex) -> None:
    """
    Compute range IDs for inequality predicates in a vertex.
    This function modifies the vertex's predicates by setting their range_id.
    """
    for predicate in vertex.inequalities:
        range_table_name = f"{vertex.relation_name}_{predicate.col_id}_histogram"
        bucket_id = compute_range_id(con, range_table_name, predicate)
        if bucket_id is not None:
            predicate.set_range_id(bucket_id)
        else:
            print(f"Warning: No bucket found for predicate {predicate}!!!")
