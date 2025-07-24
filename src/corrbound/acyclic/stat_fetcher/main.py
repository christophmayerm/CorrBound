import time
from duckdb import DuckDBPyConnection

from corrbound.acyclic.dot_prod_stat_fetcher.dot_prod import compute_vDSB

from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
from corrbound.config.benchmark_schema import load_benchmark_schema, BenchmarkSchema

from corrbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.stat_fetcher.join_pool_statistics import compute_join_pool_domain_sizes
from corrbound.acyclic.stat_fetcher.jg_pred_stats import fetch_predicate_norms
from corrbound.acyclic.stat_fetcher.vertex_base_stats import fetch_base_norms
from corrbound.acyclic.stat_fetcher.vertex_local_pred_stats import compute_predicate_ids, compute_predicate_selectivities

from corrbound.utils.types import Stats, DotProdStats


def fetch_statistics_for_query(config: CorrBoundConfig, db_manager: DatabaseManager, jg: JoinGraph) -> Stats:
    """
    Fetch statistics for a given query.
    """
    con: DuckDBPyConnection = db_manager.create_or_load_db(read_only=True)
    # Use the standalone fetch_statistics function
    # time the function
    statistics = _fetch_statistics(con, jg, config.p_max)
    con.close()

    for _, value in statistics.items():
        # print(key, value)
        assert len(value) > 0

    return statistics


def _fetch_statistics(con: DuckDBPyConnection, join_graph: JoinGraph, max_p: int) -> dict[tuple[str, str], list[float]]:
    """
    Main function to fetch all statistics for a join graph.
    Returns a dictionary mapping (alias, column) to statistics.
    """
    # # Print all vertices for debugging
    # for v in join_graph.vertices.values():
    #     print(v)

    # 1. Compute MCV and range IDs for all vertices
    compute_predicate_ids(con, join_graph)

    # 1.1 Compute most selective predicates
    compute_predicate_selectivities(con, join_graph)

    # 2. Fetch predicate norms for each join column
    statistics: dict[tuple[str, str], list[float]] = fetch_predicate_norms(con, join_graph, max_p)

    # 3. Compute join pool domain sizes
    compute_join_pool_domain_sizes(con, join_graph, statistics)

    # 4. Compute base norms
    statistics = fetch_base_norms(con, join_graph, statistics, max_p)

    return statistics
