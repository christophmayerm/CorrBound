# pyright: basic

from ortools.linear_solver import pywraplp
import numpy as np

from corrbound.solver.solver_utils import print_objective
from corrbound.solver.additivity_lp_variables import create_additivity_lp_variables
from corrbound.solver.statistics_inequalities import (
    add_corr_norms_inequalities,
    add_dot_product_inequalities,
    add_statistics_inequalities,
)
from corrbound.utils.types import CorrStats, Stats, DotProdStats, AliasColPair
from corrbound.config.paths import CorrBoundPaths

# Optional hook used by corrbound.solver.lp_export (LP JSON export for the C++ timing runner):
# called as LP_MODEL_HOOK(solver, status) right after Solve(). None (default) = no-op.
LP_MODEL_HOOK = None

def run_berge_lp_solver(
    join_pool_map: dict[AliasColPair, int],
    join_pool_alias_map: dict[str, list[int]],
    aliases: list[str],
    statistics_dict: Stats,
    dot_product_stats: DotProdStats,
    corr_norms_stats: CorrStats,
    demo_mode: bool = False,
    verbose: bool = False,
    query_id: int = -1,
) -> tuple[float, list[tuple[str, float]]]:
    # initialize solver and create variables for the lp program
    solver = pywraplp.Solver.CreateSolver("GLOP")

    # join_pool_map = join_graph.join_pool_map
    # join_pool_alias_map = join_graph.join_pool_alias_map
    # aliases = join_graph.vertices.keys()

    if verbose:
        print("\n\n")
        print("----> join_pool_map: ", join_pool_map)
        print("----> join_pool_alias_map: ", join_pool_alias_map)
        print("----> aliases: ", aliases)

    # add constraints
    lp_variables, objective_entropy = create_additivity_lp_variables(
        solver,
        join_pool_map,
        join_pool_alias_map,
        aliases,
        verbose=verbose,
    )

    # add statistics inequalities
    add_statistics_inequalities(
        solver,
        lp_variables,
        statistics_dict,
        join_pool_map,
        join_pool_alias_map,
        verbose=verbose,
    )

    # add dot product inequalities
    if dot_product_stats:
        add_dot_product_inequalities(
            solver,
            lp_variables,
            dot_product_stats,
            join_pool_alias_map,
            verbose=True,
        )

    if corr_norms_stats:
        add_corr_norms_inequalities(
            solver,
            lp_variables,
            corr_norms_stats,
        )

    if verbose:
        # print the constraints
        for constraint in solver.constraints():
            print(f"{constraint.name()}: {constraint.ub()}")

        print("----> objective entropy: ")
        print_objective(objective_entropy, lp_variables)

    status = solver.Solve()
    if LP_MODEL_HOOK is not None:
        LP_MODEL_HOOK(solver, status)

    if status == pywraplp.Solver.OPTIMAL:
        solution = solver.Objective().Value()
        print("\nConstraints used in the optimal solution:")
        for constraint in solver.constraints():
            dual_value = constraint.dual_value()
            if dual_value > 0:
                print(f"{constraint.name()}: dual value = {dual_value}")
        print(f"solution: {2 ** solution}")
    else:
        solution = np.inf

    ## export linear program
    #lp_file = f"{CorrBoundPaths.RESULTS_DIR}/lps/lp_{query_id}.lp"
    #with open(lp_file, "w") as f:
    #    f.write(solver.ExportModelAsLpFormat(False))
    
    if demo_mode:
        # return the active constraints
        active_constraints = []
        for constraint in solver.constraints():
            dual_value = constraint.dual_value()
            if dual_value > 0:
                active_constraints.append((constraint.name(), dual_value))
        return 2**solution, active_constraints

    return 2**solution, []
