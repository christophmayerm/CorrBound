from duckdb import DuckDBPyConnection

from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.stat_fetcher.vertex_local_pred_stats import compute_predicate_ids

from corrbound.join_corr.sql_corr_norms_fetcher import fetch_corr_norms
from corrbound.utils.types import CorrStats


def fetch_corr_stats_for_query(config: CorrBoundConfig, db_manager: DatabaseManager, jg: JoinGraph) -> CorrStats:
    """
    Fetch correlation statistics for a given query.
    """
    con: DuckDBPyConnection = db_manager.create_or_load_db(read_only=True)
    # Use the standalone fetch_statistics function
    statistics = fetch_corr_norms(con, jg, config.p_max)
    con.close()

    for _, value in statistics.items():
        # print(key, value)
        assert len(value) > 0

    return statistics


def _fetch_corr_statistics(con: DuckDBPyConnection, join_graph: JoinGraph, max_p: int) -> CorrStats:
    """
    Main function to fetch all correlation statistics for a join graph.
    Returns a dictionary mapping (alias, column) to statistics.
    """

    # # 1. Compute MCV and range IDs for all vertices
    # compute_predicate_ids(con, join_graph)

    # 2. Fetch predicate norms for each pair of join columns (if any)
    statistics: CorrStats = fetch_corr_norms(con, join_graph, max_p)

    return statistics
