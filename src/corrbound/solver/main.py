from corrbound.acyclic.join_graph.join_graph import JoinGraph

from corrbound.solver.berge_lp_solver import run_berge_lp_solver
from corrbound.solver.basic_lp_solver import run_base_lp_solver
from corrbound.utils.types import CorrStats, Stats, DotProdStats


def run_solver(
    join_graph: JoinGraph,
    statistics_dict: Stats,
    dot_product_stats: DotProdStats,
    corr_norms_stats: CorrStats,
    method: str = "berge",
    demo_mode: bool = False,
    verbose: bool = False,
    query_id: int = -1,
):

    join_pool_map = join_graph.join_pool_map
    join_pool_alias_map = join_graph.join_pool_alias_map
    aliases = list(join_graph.vertices.keys())

    if method == "berge":
        return run_berge_lp_solver(
            join_pool_map,
            join_pool_alias_map,
            aliases,
            statistics_dict,
            dot_product_stats,
            corr_norms_stats,
            demo_mode=demo_mode,
            verbose=verbose,
            query_id=query_id,
        )
    elif method == "base":
        return run_base_lp_solver(
            join_pool_map,
            join_pool_alias_map,
            aliases,
            statistics_dict,
            corr_norms_stats,
            demo_mode=demo_mode,
            verbose=verbose,
            query_id=query_id,
        )
    else:
        raise ValueError(f"Method {method} not supported")
