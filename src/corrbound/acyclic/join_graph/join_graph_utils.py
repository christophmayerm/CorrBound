import itertools

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.utils.types import AliasColPair


def get_subqueries(join_graph: JoinGraph, num_tables: int, self_join: bool) -> list[tuple[int, list[AliasColPair]]]:
    """
    Generate all possible subqueries for up to the given number of tables.
    """
    subqueries: list[tuple[int, list[AliasColPair]]] = []
    for n in range(2, num_tables + 1):  # [2, 3, ..., num_tables]
        subqueries.extend(_get_subqueries(join_graph, n, self_join))
    return subqueries


def get_subqueries_w_n_tables(
    join_graph: JoinGraph, num_tables: int, self_join: bool
) -> list[tuple[int, list[AliasColPair]]]:
    """
    Generate all possible subqueries for up to the given number of tables.
    """
    subqueries: list[tuple[int, list[AliasColPair]]] = _get_subqueries(join_graph, num_tables, self_join)
    return subqueries


def _get_subqueries(
    join_graph: JoinGraph, num_tables: int, self_join: bool = False
) -> list[tuple[int, list[AliasColPair]]]:
    """
    Get all possible subqueries for the given number of tables.
    Return: a list of
    pool_id -> list of alias-col pairs
    """
    valid_combinations: list[tuple[int, list[AliasColPair]]] = []
    for pool_id, joins in join_graph.join_pool_map_rev.items():
        if len(joins) < num_tables:  # not enough tables to form a valid combination
            continue

        table_combinations = []
        # Generate table combinations (with replacement for self-joins)
        if self_join:
            table_combinations = itertools.combinations_with_replacement(joins, num_tables)
        else:
            table_combinations = itertools.combinations(joins, num_tables)
        # filter out the ones that have all the same tables
        # it's ok to have duplicates in the list
        for tables in table_combinations:
            # materialize the tables
            tables = list(tables)

            if len(set(tables)) <= 1:
                continue
            valid_combinations.append((pool_id, tables))

    return valid_combinations
