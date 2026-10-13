import itertools
import time
from duckdb import DuckDBPyConnection

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.join_graph.predicate import EqualityPredicate, InequalityPredicate
from corrbound.acyclic.join_graph.vertex import Vertex
from corrbound.utils.types import DotProdStats, AliasColPair

from corrbound.utils.sql_execution import execute_fetchone_sql

from corrbound.acyclic.dot_prod_stat_fetcher.dot_prod_utils import (
    create_join_conditions_filtered,
)
from corrbound.acyclic.join_graph.join_graph_utils import get_subqueries
from corrbound.acyclic.dot_prod_stat_fetcher.precomp_dot_prod import get_precomp_ineq_pred_sql, get_precomp_eq_pred_sql


def _get_eq_pred_sql(
    con: DuckDBPyConnection, predicate: EqualityPredicate, vertex: Vertex, pred_computation: str
) -> str | None:
    if pred_computation == "exact":
        return predicate.to_sql(f"{vertex.alias}")
    else:
        return get_precomp_eq_pred_sql(con, predicate, vertex)


def _get_ineq_pred_sql(
    con: DuckDBPyConnection, predicate: InequalityPredicate, vertex: Vertex, pred_computation: str
) -> str | None:
    if pred_computation == "exact":
        return predicate.to_sql(f"{vertex.alias}")
    else:
        return get_precomp_ineq_pred_sql(con, predicate, vertex)


def compute_exact_join_size(
    con: DuckDBPyConnection,
    join_graph: JoinGraph,
    alias_col_pairs: list[AliasColPair],
) -> int:
    """
    Compute the exact join size for the given tables and join condition.
    """
    sql = _compute_exact_dot_product(con, join_graph, alias_col_pairs, "exact")
    return execute_fetchone_sql(con, sql)[0]


def _compute_exact_dot_product(
    con: DuckDBPyConnection,
    join_graph: JoinGraph,
    alias_col_pairs: list[AliasColPair],
    pred_computation: str,  # exact, precomp
) -> str:
    """
    Compute the dot product for the given tables and join condition.
    Generate the SQL query. We compute the result in a factorized way.
    Assume we have a table R(X,Y) and S(X,Z) and some predicates on R and S
    WITH R_filtered AS (
        SELECT X, COUNT(*) as cnt_r
        FROM R
        WHERE Y > 10
        GROUP BY X
    ),
    S_filtered AS (
        SELECT X, COUNT(*) as cnt_s
        FROM S
        WHERE Z < 100
        GROUP BY X
    )
    SELECT SUM(cnt_r * cnt_s) as dot_product
    FROM R_filtered
    JOIN S_filtered ON R_filtered.X = S_filtered.X;
    We return the SQL query.
    """
    unfiltered_table_sqls: list[str] = []
    for _, (alias, join_col) in enumerate(alias_col_pairs):
        vertex = join_graph.vertices[alias]
        sql = f"""
        {alias}_filtered AS (
            SELECT {join_col}, COUNT(*) as cnt_{alias}
            FROM {vertex.relation_name} AS {alias}
            GROUP BY {join_col}
        )"""
        unfiltered_table_sqls.append(sql)

    filtered_tables: list[str] = []
    for idx, (alias, join_col) in enumerate(alias_col_pairs):
        vertex = join_graph.vertices[alias]
        pred_sqls: list[str] = []
        for pred in vertex.inequalities:
            sql = _get_ineq_pred_sql(con, pred, vertex, pred_computation)
            if sql is not None:
                pred_sqls.append(sql)
        for pred in vertex.equalities:
            sql = _get_eq_pred_sql(con, pred, vertex, pred_computation)
            if sql is not None:
                pred_sqls.append(sql)
        if len(pred_sqls) == 0:
            # use the unfiltered table
            filtered_tables.append(unfiltered_table_sqls[idx])
            continue
        filtered_sql = " AND ".join(pred_sqls)
        # print(filtered_tables)

        sql = f"""
        {alias}_filtered AS (
            SELECT {join_col}, COUNT(*) as cnt_{alias}
            FROM {vertex.relation_name} AS {alias}
            {f"WHERE {filtered_sql}" if filtered_sql else ""}
            GROUP BY {join_col}
        )"""
        filtered_tables.append(sql)

    assert len(unfiltered_table_sqls) == len(filtered_tables)

    dot_product_col = " * ".join([f"cnt_{alias}" for alias, _ in alias_col_pairs])
    from_clause = [f"{alias}_filtered" for alias, _ in alias_col_pairs]
    join_conditions = create_join_conditions_filtered(alias_col_pairs, suffix="_filtered")

    sql = f"""
    WITH {", ".join(filtered_tables)}
    SELECT SUM({dot_product_col}) as dot_product
    FROM {", ".join(from_clause)}
    WHERE {" AND ".join(join_conditions)}
    """

    return sql


def _get_un_filtered_table_sqls(
    con: DuckDBPyConnection,
    join_graph: JoinGraph,
    alias_col_pairs: list[AliasColPair],
    pred_computation: str,  # exact, precomp
) -> tuple[list[str], list[list[str]]]:
    """
    Get the unfiltered table sqls for the given tables and join condition.
    """
    unfiltered_table_sqls: list[str] = []
    for _, (alias, join_col) in enumerate(alias_col_pairs):
        vertex = join_graph.vertices[alias]
        sql = f"""
        {alias}_filtered AS (
            SELECT {join_col}, COUNT(*) as cnt_{alias}
            FROM {vertex.relation_name} AS {alias}
            GROUP BY {join_col}
        )"""
        unfiltered_table_sqls.append(sql)

    filtered_table_sqls: list[list[str]] = []  # one list for each table
    for _, (alias, join_col) in enumerate(alias_col_pairs):
        vertex = join_graph.vertices[alias]

        filtered_sqls: list[str] = []
        for predicate in vertex.inequalities:
            filtered_sql = _get_ineq_pred_sql(con, predicate, vertex, pred_computation)

            if filtered_sql is not None:
                sql = f"""
                {alias}_filtered AS (
                    SELECT {join_col}, COUNT(*) as cnt_{alias}
                    FROM {vertex.relation_name} AS {alias}
                    WHERE {filtered_sql}
                    GROUP BY {join_col}
                )"""
                filtered_sqls.append(sql)
        for predicate in vertex.equalities:
            filtered_sql = _get_eq_pred_sql(con, predicate, vertex, pred_computation)

            if filtered_sql is not None:
                sql = f"""
                {alias}_filtered AS (
                    SELECT {join_col}, COUNT(*) as cnt_{alias}
                    FROM {vertex.relation_name} AS {alias}
                    WHERE {filtered_sql}
                    GROUP BY {join_col}
                )"""
                filtered_sqls.append(sql)

        filtered_table_sqls.append(filtered_sqls)

    assert len(unfiltered_table_sqls) == len(filtered_table_sqls)

    return unfiltered_table_sqls, filtered_table_sqls


def _compute_exact_dot_product_one_effective_pred(
    con: DuckDBPyConnection,
    join_graph: JoinGraph,
    alias_col_pairs: list[AliasColPair],
    pred_computation: str,  # exact, precomp
) -> list[str]:
    """
    Compute the dot product for the given tables and join condition.
    Return a list of SQL queries, one for each effective predicate.
    Each SQL is of the form:
    SELECT COUNT(*) as dot_product
    FROM {tables as alias1, alias2, ...}
    WHERE {join conditions} AND {one of the predicates on one of the tables}
    """

    unfiltered_table_sqls, filtered_table_sqls = _get_un_filtered_table_sqls(
        con, join_graph, alias_col_pairs, pred_computation
    )
    table_combinations: list[list[str]] = []
    # create a version with all unfiltered tables
    table_combinations.append(unfiltered_table_sqls)

    # create a version with exactly one filtered table
    for filtered_idx, filtered_sqls in enumerate(filtered_table_sqls):
        for filtered_sql in filtered_sqls:
            # Create a combination with the filtered SQL and all unfiltered SQLs from other indexes
            combination = [filtered_sql] + [
                unfiltered_sql
                for unfiltered_idx, unfiltered_sql in enumerate(unfiltered_table_sqls)
                if unfiltered_idx != filtered_idx
            ]
            table_combinations.append(combination)

    # for each table combination, we can create a sql
    dot_product_col = " * ".join([f"cnt_{alias}" for alias, _ in alias_col_pairs])
    from_clause = [f"{alias}_filtered" for alias, _ in alias_col_pairs]
    join_conditions = create_join_conditions_filtered(alias_col_pairs, suffix="_filtered")

    sqls: list[str] = []
    for table_combination in table_combinations:
        sql = f"""
        WITH {", ".join(table_combination)}
        SELECT SUM({dot_product_col}) as dot_product
        FROM {", ".join(from_clause)}
        WHERE {" AND ".join(join_conditions)}
        """
        sqls.append(sql)

    return sqls


def _compute_exact_dot_product_every_effective_pred(
    con: DuckDBPyConnection,
    join_graph: JoinGraph,
    alias_col_pairs: list[AliasColPair],
    pred_computation: str,  # exact, precomp
) -> list[str]:
    """
    One pred for each table.
    """
    unfiltered_table_sqls, filtered_table_sqls = _get_un_filtered_table_sqls(
        con, join_graph, alias_col_pairs, pred_computation
    )
    # if a filtered table has no predicates, we just use the unfiltered table
    for filtered_idx, filtered_sqls in enumerate(filtered_table_sqls):
        if len(filtered_sqls) == 0:
            filtered_table_sqls[filtered_idx].append(unfiltered_table_sqls[filtered_idx])

    # take the cartesian product of the filtered tables
    table_combinations = [list(t) for t in itertools.product(*filtered_table_sqls)]

    # for each table combination, we can create a sql
    dot_product_col = " * ".join([f"cnt_{alias}" for alias, _ in alias_col_pairs])
    from_clause = [f"{alias}_filtered" for alias, _ in alias_col_pairs]
    join_conditions = create_join_conditions_filtered(alias_col_pairs, suffix="_filtered")

    sqls: list[str] = []
    for table_combination in table_combinations:
        sql = f"""
        WITH {", ".join(table_combination)}
        SELECT SUM({dot_product_col}) as dot_product
        FROM {", ".join(from_clause)}
        WHERE {" AND ".join(join_conditions)}
        """
        sqls.append(sql)

    return sqls


def compute_vDSB(
    con: DuckDBPyConnection,
    join_graph: JoinGraph,
    num_tables: int,
    self_join: bool,
    pred_computation: str,  # exact, precomp
    pred_type: str,  # min, every, all
) -> tuple[DotProdStats, float]:
    """
    Compute value-based DSB (Degree Sequence Bound) with exact predicate.
    Note that this is not used in the CorrBound paper. Only for testing purposes.
    """
    start_time = time.time()
    valid_combinations = get_subqueries(join_graph, num_tables, self_join)

    results: DotProdStats = []
    if pred_type == "all":
        # only one sql
        for pool_id, alias_col_pairs in valid_combinations:
            sql = _compute_exact_dot_product(con, join_graph, alias_col_pairs, pred_computation)
            # print(sql)

            dot_product_cardinality: int = execute_fetchone_sql(con, sql)[0]
            alias_list = [alias for alias, _ in alias_col_pairs]
            results.append((pool_id, alias_list, dot_product_cardinality))

    else:
        # multiple sqls and we need to take the min
        for pool_id, alias_col_pairs in valid_combinations:
            sqls = []
            if pred_type == "min":
                sqls = _compute_exact_dot_product_one_effective_pred(con, join_graph, alias_col_pairs, pred_computation)
            elif pred_type == "every":
                sqls = _compute_exact_dot_product_every_effective_pred(
                    con, join_graph, alias_col_pairs, pred_computation
                )

            # execute the sqls and get the smallest dot product
            dot_products: list[int] = []
            for sql in sqls:
                dot_product_cardinality: int = execute_fetchone_sql(con, sql)[0]
                dot_products.append(dot_product_cardinality)
            min_dot_product: int = min(dot_products)

            alias_list = [alias for alias, _ in alias_col_pairs]
            results.append((pool_id, alias_list, min_dot_product))

    estimation_time = (time.time() - start_time) * 1000

    return results, estimation_time
