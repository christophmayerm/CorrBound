# pyright: reportMissingTypeStubs=false, reportOperatorIssue=false
# pyright: reportUnknownVariableType=information, reportUnknownMemberType=information, reportUnknownArgumentType=information

from ortools.linear_solver import pywraplp
import numpy as np

from corrbound.solver.solver_utils import entropy
from corrbound.utils.types import CorrStats, Stats, DotProdStats, AliasColPair


def add_corr_norms_inequalities(
    solver: pywraplp.Solver,
    lp_variables: dict[str, pywraplp.Variable],
    corr_norms_stats: CorrStats,
):
    """
    Add corr norms inequalities to the solver.
    For each pair of join vars X and Y and other vars Z in the same relation, we add the following inequality:
    h(XYZ) + p * h(XZ|Y) + q * h(YZ|X) <= log2(corr_norm_p_q)
    """
    counter = 1
    for (alias, pool_id1, pool_id2), index_norms in corr_norms_stats.items():

        for p, q, norm in index_norms:
            constraint, contraint_id = _create_corr_norm_inequality(
                lp_variables, alias, pool_id1, pool_id2, p, q, norm, counter
            )
            solver.Add(constraint, contraint_id)
            counter += 1

        # p_max = int(np.log2(len(norms)))
        # for p in range(1, p_max + 1):
        #     for q in range(1, p_max + 1):
        #         # e.g., if p_max = 6, then norms[0] = corr_1_1, norms[1] = corr_1_2, ... norms[6] = corr_2_1, norms[7] = corr_2_2, ...
        #         norm = norms[p * p_max + q - 1]
        #         constraint, contraint_id = _create_corr_norm_inequality(
        #             lp_variables, alias, pool_id1, pool_id2, p, q, norm, counter
        #         )
        #         solver.Add(constraint, contraint_id)
        #         counter += 1

    # # for debug: add manual constraints
    # # h(0C_1_2) - h(2) <= log2(6.85)
    # constraint, contraint_id = (
    #     lp_variables["0C_1_2"] - lp_variables["2"] <= np.log2(6.85),
    #     "Manual Corr Norm Ineq. 1: h(0C_1_2) - h(2) <= log2(6.85)",
    # )
    # solver.Add(constraint, contraint_id)


def _create_corr_norm_inequality(
    lp_variables: dict[str, pywraplp.Variable],
    alias: str,
    pool_id1: int,
    pool_id2: int,
    p: int,
    q: int,
    corr_norm: float,
    counter: int,
):
    """
    Create a corr norm inequality for the given parameters.
    h(XYZ) + p * h(XZ|Y) + q * h(YZ|X) <= log2(corr_norm_p_q), or equivalently,
    (p + q + 1) * h(XYZ) - p * h(X) - q * h(Y) <= log2(corr_norm_p_q)
    """
    hX = str(pool_id1)
    hY = str(pool_id2)
    h_star = entropy([str(pool_id1), str(pool_id2), f"0{alias}"])

    # # --- DEBUG PRINT ---
    # if hX == "1" and hY == "2":  # Or whatever identifies your specific case
    #     print(f"[corr_norm] Using keys: h_star='{h_star}', hX='{hX}', hY='{hY}'")
    # # --- END DEBUG ---

    constraint, contraint_id = (
        (p + q + 1) * lp_variables[h_star] - p * lp_variables[hX] - q * lp_variables[hY] <= np.log2(corr_norm),
        f"Corr Norm Ineq. {counter}: ({p} + {q} + 1) * h({h_star}) - {p} * h({hX}) - {q} * h({hY}) <= log2({corr_norm})",
    )
    return constraint, contraint_id


def add_dot_product_inequalities(
    solver: pywraplp.Solver,
    lp_variables: dict[str, pywraplp.Variable],
    dot_product_stats: DotProdStats,
    join_pool_alias_map: dict[str, list[int]],
    verbose: bool = True,
):
    """
    Add dot product inequalities to the solver.
    Input:
        dot_product_stats: list[join_pool_id, alias_list, dot_product], the dot product statistics
    """
    # print(lp_variables)
    for pool_id, alias_list, dot_product in dot_product_stats:
        _add_dot_product_inequality(
            solver, lp_variables, f"{pool_id}", alias_list, dot_product, join_pool_alias_map, verbose
        )


def _add_dot_product_inequality(
    solver: pywraplp.Solver,
    lp_variables: dict[str, pywraplp.Variable],
    X: str,
    Ys: list[str],
    dot_product: float,
    join_pool_alias_map: dict[str, list[int]],
    verbose: bool = False,
):
    """
    Add dot product inequalities to the solver. The inequalities are of the form:
        h(X) + h(Y1|X) + h(Y2|X) + ... + h(Yk|X) <= log2(<deg(Y1|X), deg(Y2|X), ..., deg(Yk|X)>),
        i.e., <= dot product
    By using h(XY) = h(X) + h(Y|X), we can rewrite it as:
        h(XY1) + h(XY2) + ... + h(XYk) - (k-1)*h(X) <= dot_product
    Input:
        X: str, the alias of the join column
        Ys: list[str], the aliases of the other variables in the dot product
        dot_product: float, the dot product of the degrees of the join columns
    """

    if dot_product < 0:
        # a sketch estimate can be negative: no bound (the solver would drop the NaN bound log2(<0) anyway)
        return

    variables = []

    constraint_texts = []
    for Y in Ys:
        alias_pool_ids = join_pool_alias_map[Y]

        XY_entropy = entropy([str(pool_id) for pool_id in alias_pool_ids] + [f"0{Y}"])
        # XY_entropy = entropy([X, f"0{Y}"])
        variables.append(lp_variables[XY_entropy])
        constraint_texts.append(f"h({XY_entropy})")

    constraint, contraint_id = (
        solver.Sum(variables) - (len(Ys) - 1) * lp_variables[X] <= np.log2(float(dot_product)),
        "Dot Product Ineq. : " + " + ".join(constraint_texts) + f" - {len(Ys) - 1}*h({X}) <= log2({dot_product})",
    )
    if verbose:
        print(f"Constraint {contraint_id}")

    solver.Add(constraint, contraint_id)


def add_statistics_inequalities(
    solver: pywraplp.Solver,
    lp_variables: dict[str, pywraplp.Variable],
    statistics_dict: Stats,  # [(alias, join_column)] -> [lp_norm]
    join_pool_map: dict[AliasColPair, int],
    join_pool_alias_map: dict[str, list[int]],
    verbose: bool = False,
):
    """
    Add statistics inequalities to the solver.
    The original form is:
        h(X) + k * h(Y|X) <= log2||deg(Y|X)||^k_k
    By using h(XY) = h(X) + h(Y|X), we can rewrite it as:
        k*h(XY) - (k-1)*h(X) <= k * log2(||deg(Y|X)||_k)
    """

    counter = 1

    for key, norms in statistics_dict.items():
        alias, join_column = key
        pool_id = join_pool_map[(alias, join_column)]
        alias_pool_ids = join_pool_alias_map[alias]

        alias_star_entropy = entropy([str(pool_id) for pool_id in alias_pool_ids] + [f"0{alias}"])
        join_variable_entropy = str(pool_id)

        # --- DEBUG PRINT ---
        #if alias_star_entropy.startswith("0C"):  # Or a better condition
        #    print(f"[stats_ineq] Using keys: alias_star='{alias_star_entropy}', join_var='#{join_variable_entropy}'")
        # --- END DEBUG ---

        # print(f"alias_star_entropy: {alias_star_entropy}, join_variable_entropy: {join_variable_entropy}")

        for p, norm in enumerate(norms):
            if p == 0:  # skip l0 norm
                continue

            if p == len(norms) - 1:  # linf norm
                constraint, contraint_id = (
                    lp_variables[alias_star_entropy] - lp_variables[join_variable_entropy] <= np.log2(float(norm)),
                    f"Statistics Ineq. {counter}: h({alias_star_entropy}) - h({join_variable_entropy}) <= log2({norm}) | inf | {alias}.{join_column}",
                )
                if verbose:
                    print(
                        f"Statistics Ineq. {counter}: h({alias_star_entropy}) - h({join_variable_entropy}) <= log2({norm})"
                    )
                solver.Add(constraint, contraint_id)
            else:  # l1, l2, ...
                constraint, contraint_id = (
                    p * lp_variables[alias_star_entropy] - (p - 1) * lp_variables[join_variable_entropy]
                    <= p * np.log2(float(norm)),
                    f"Statistics Ineq. {counter}: {p} * h({alias_star_entropy}) - {p - 1} * h({join_variable_entropy}) <= {p} * log2({norm}) | {p} | {alias}.{join_column}",
                )
                if verbose:
                    print(
                        f"Statistics Ineq. {counter}: {p} * h({alias_star_entropy}) - {p - 1} * h({join_variable_entropy}) <= {p} * log2({norm})"
                    )
                solver.Add(constraint, contraint_id)

            counter += 1
