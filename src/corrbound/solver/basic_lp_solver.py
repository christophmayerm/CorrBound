import numpy as np
from ortools.linear_solver import pywraplp

from corrbound.solver.all_combination_lp_variables import create_and_get_lp_variables
from corrbound.solver.basic_shannon_inequalities import (
    add_basic_shannon_monotonicity_inequalities,
    add_basic_shannon_submodularity_inequalities,
)
from corrbound.solver.statistics_inequalities import add_corr_norms_inequalities, add_statistics_inequalities
from corrbound.utils.types import CorrStats, Stats, AliasColPair


def run_base_lp_solver(
    join_pool_map: dict[AliasColPair, int],
    join_pool_alias_map: dict[str, list[int]],
    aliases: list[str],
    statistics_dict: Stats,
    corr_norms_stats: CorrStats,
    demo_mode: bool = False,
    verbose: bool = False,
    query_id: int = -1,
) -> tuple[float, list[tuple[str, float]]]:
    # initialize solver and create variables for the lp program
    solver = pywraplp.Solver.CreateSolver("GLOP")
    # solver = pywraplp.Solver.CreateSolver("CBC")

    # add constraints
    lp_variables, objective_entropy, entropy_variables_combinations = create_and_get_lp_variables(
        solver,
        set(join_pool_map.values()),
        aliases,
        verbose=False,
    )

    add_basic_shannon_monotonicity_inequalities(
        solver,
        lp_variables,
        entropy_variables_combinations,
        verbose=False,
    )
    add_basic_shannon_submodularity_inequalities(
        solver,
        lp_variables,
        entropy_variables_combinations,
        verbose=False,
    )

    # add statistics inequalities
    add_statistics_inequalities(
        solver,
        lp_variables,
        statistics_dict,
        join_pool_map,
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
        print("----> objective entropy: ", objective_entropy)
        # print all constraints
        for constraint in solver.constraints():
            print(constraint.name(), constraint.ub(), constraint.lb())

    solver.Maximize(lp_variables[objective_entropy])

    status = solver.Solve()

    if status == pywraplp.Solver.OPTIMAL:
        solution = solver.Objective().Value()
        # if verbose:
        print("\nConstraints used in the optimal solution:")
        for constraint in solver.constraints():
            dual_value = constraint.dual_value()
            if dual_value > 0:
                print(f"{constraint.name()}: dual value = {dual_value}")
        print(f"solution: {2 ** solution}")
    else:
        solution = np.inf

    if demo_mode:
        # return the active constraints
        active_constraints = []
        for constraint in solver.constraints():
            dual_value = constraint.dual_value()
            if dual_value > 0:
                active_constraints.append((constraint.name(), dual_value))
        return 2**solution, active_constraints

    return 2**solution, []
