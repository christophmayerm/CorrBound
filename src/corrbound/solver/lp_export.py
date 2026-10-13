"""Export the Python Berge LP (the OR-Tools/GLOP model built by
``corrbound.solver.berge_lp_solver``) to the JSON exchange format read by the C++ timing
runner ``corrbound_parallel`` (see ``docs/LP_JSON_FORMAT.md``).

The export walks the *built* OR-Tools model, so the exported LP is exactly the LP the Python
solver solved (same variables, same coefficients, same right-hand sides in log2):

* variables    -> ``query_vars``           ({"<index>": "<name>"}, bounds must be [0, inf))
* objective    -> ``objective_function``   ({"<index>": coef}, maximise, no offset)
* rows named "Mono Ineq." / "Additivity Ineq." (monotonicity + additivity = the Berge Shannon
  rows)        -> ``shannon_optimized``    (normalised to ``A.h >= 0``; ``A.h <= 0`` rows negated)
* every other row ("Statistics Ineq.", "Dot Product Ineq.", "Corr Norm Ineq.")
               -> ``query_stats_ineq``     (``A.h <= rhs``; the runner adds the redundant ``0 <=``)
* rows whose upper bound is +inf in the OR-Tools model are dropped (vacuous). This happens when a 2-way
  SVD dot product is negative: ``np.log2(negative)`` is NaN, which OR-Tools stores as +inf, so GLOP
  ignores the row as well (counted as ``skipped_rhs_+inf`` in ``row_kinds``).

Usage::

    from corrbound.solver.lp_export import capture_lp_models, write_lp_json
    with capture_lp_models() as models:
        corrbound.estimate(sql, qid)          # any call that ends in run_berge_lp_solver
    lp = models[-1]
    write_lp_json(lp, out_dir, "3_subq_0")

``solve_lp_json`` is the scipy/HiGHS reference solver of docs/LP_JSON_FORMAT.md section 3.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
from collections import Counter
from typing import Any, Iterator

SHANNON_PREFIXES = ("Mono Ineq.", "Additivity Ineq.")
STAT_PREFIXES = ("Statistics Ineq.", "Dot Product Ineq.", "Corr Norm Ineq.")
KINDS = ("query_vars", "objective_function", "shannon_optimized", "query_stats_ineq")

# rhs written for a statistics row whose Python rhs is -inf/nan (log2 of a zero statistic): the
# Python LP is then infeasible (GLOP != OPTIMAL -> estimate inf); a negative finite rhs keeps the
# JSON valid and makes the HiGHS LP infeasible as well (runner writes 'nan').
INFEASIBLE_RHS = -1.0


def _num(x: float) -> float | int:
    """JSON number; integral values as int (smaller files, exact)."""
    if float(x).is_integer() and abs(x) < 2**53:
        return int(x)
    return float(x)


def lp_from_solver(solver: Any, status: int | None = None) -> dict:
    """Convert a built pywraplp.Solver (Berge LP) into an exportable dict."""
    from ortools.linear_solver import pywraplp

    variables = list(solver.variables())
    n = len(variables)
    for i, v in enumerate(variables):
        if v.index() != i:
            raise ValueError(f"variable indices are not 0..n-1 (got {v.index()} at position {i})")
        if v.lb() != 0.0 or not math.isinf(v.ub()):
            raise ValueError(f"variable {v.name()} has bounds [{v.lb()}, {v.ub()}], expected [0, inf)")

    obj = solver.Objective()
    if not obj.maximization():
        raise ValueError("objective is not a maximisation")
    if obj.offset() != 0.0:
        raise ValueError(f"objective has an offset {obj.offset()}")
    objective = {}
    for v in variables:
        c = obj.GetCoefficient(v)
        if c != 0.0:
            objective[str(v.index())] = _num(c)

    shannon: list[dict] = []
    stats: list[dict] = []
    kinds: Counter = Counter()
    for con in solver.constraints():
        name = con.name()
        coefs = {}
        for v in variables:
            c = con.GetCoefficient(v)
            if c != 0.0:
                coefs[v.index()] = c
        lb, ub = con.lb(), con.ub()
        if name.startswith(SHANNON_PREFIXES):
            kinds[name.split(":")[0]] += 1
            if lb == 0.0 and math.isinf(ub) and ub > 0:
                row = coefs  # A.h >= 0
            elif ub == 0.0 and math.isinf(lb) and lb < 0:
                row = {k: -c for k, c in coefs.items()}  # A.h <= 0  ->  (-A).h >= 0
            else:
                raise ValueError(f"unexpected bounds [{lb}, {ub}] on Shannon row {name!r}")
            shannon.append({"variables": {str(k): _num(c) for k, c in sorted(row.items())}})
        else:
            prefix = next((p for p in STAT_PREFIXES if name.startswith(p)), "other")
            kinds[prefix] += 1
            if not (math.isinf(lb) and lb < 0):
                raise ValueError(f"unexpected lower bound {lb} on statistics row {name!r}")
            if math.isinf(ub) and ub > 0:
                kinds["skipped_rhs_+inf"] += 1  # vacuous row
                continue
            if not math.isfinite(ub):
                kinds["rhs_-inf_or_nan"] += 1
                ub = INFEASIBLE_RHS
            stats.append({"variables": {str(k): _num(c) for k, c in sorted(coefs.items())}, "rhs": float(ub)})

    optimal = status is not None and status == pywraplp.Solver.OPTIMAL
    return {
        "query_vars": {str(v.index()): v.name() for v in variables},
        "objective_function": objective,
        "shannon_optimized": shannon,
        "query_stats_ineq": stats,
        "python_status": status,
        "python_log2": obj.Value() if optimal else None,
        "python_x": [v.solution_value() for v in variables] if optimal else None,
        "row_kinds": dict(kinds),
    }


@contextlib.contextmanager
def capture_lp_models() -> Iterator[list[dict]]:
    """Within the block, every run_berge_lp_solver call appends lp_from_solver(...) to the list."""
    import corrbound.solver.berge_lp_solver as bls

    captured: list[dict] = []
    previous = bls.LP_MODEL_HOOK

    def _hook(solver, status):
        captured.append(lp_from_solver(solver, status))

    bls.LP_MODEL_HOOK = _hook
    try:
        yield captured
    finally:
        bls.LP_MODEL_HOOK = previous


def write_lp_json(lp: dict, directory: str | os.PathLike, suffix: str) -> None:
    """Write the four JSON files <kind>_<suffix>.json of one LP (suffix '3_subq_7' or '3')."""
    os.makedirs(directory, exist_ok=True)
    for kind in KINDS:
        path = os.path.join(directory, f"{kind}_{suffix}.json")
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(lp[kind], f, separators=(",", ":"))
        os.replace(tmp, path)


def _load_lp_json(directory, suffix) -> dict:
    out = {}
    for kind in KINDS:
        with open(os.path.join(directory, f"{kind}_{suffix}.json")) as f:
            out[kind] = json.load(f)
    return out


def solve_lp_json_glop(directory: str | os.PathLike, suffix: str) -> float:
    """Re-solve an exported LP with OR-Tools GLOP (the Python-path solver); log2 optimum or nan.
    Matching the Python value shows that the JSON holds the same LP (GLOP is deterministic)."""
    from ortools.linear_solver import pywraplp

    lp = _load_lp_json(directory, suffix)
    s = pywraplp.Solver.CreateSolver("GLOP")
    n = len(lp["query_vars"])
    x = [s.NumVar(0, s.infinity(), lp["query_vars"][str(i)]) for i in range(n)]
    for rows, lo, hi in ((lp["shannon_optimized"], 0.0, None), (lp["query_stats_ineq"], None, "rhs")):
        for r in rows:
            c = s.Constraint(lo if lo is not None else -s.infinity(), r[hi] if hi else s.infinity())
            for i, v in r["variables"].items():
                c.SetCoefficient(x[int(i)], v)
    o = s.Objective()
    for i, v in lp["objective_function"].items():
        o.SetCoefficient(x[int(i)], v)
    o.SetMaximization()
    return o.Value() if s.Solve() == pywraplp.Solver.OPTIMAL else math.nan


def max_violation(directory: str | os.PathLike, suffix: str, x: list[float]) -> float:
    """Largest violation of the exported rows (A.h >= 0, A.h <= rhs, h >= 0) at the point x
    (e.g. GLOP's solution, which is only feasible up to GLOP's tolerances)."""
    lp = _load_lp_json(directory, suffix)
    viol = max([0.0] + [-v for v in x])
    for r in lp["shannon_optimized"]:
        viol = max(viol, -sum(c * x[int(i)] for i, c in r["variables"].items()))
    for r in lp["query_stats_ineq"]:
        viol = max(viol, sum(c * x[int(i)] for i, c in r["variables"].items()) - r["rhs"])
    return viol


def solve_lp_json(directory: str | os.PathLike, suffix: str) -> float:
    """scipy (HiGHS) reference solve of an exported LP; returns the log2 optimum
    (docs/LP_JSON_FORMAT.md section 3; same semantics as the C++ runner)."""
    import numpy as np
    from scipy.optimize import linprog

    def ld(kind):
        with open(os.path.join(directory, f"{kind}_{suffix}.json")) as f:
            return json.load(f)

    n = len(ld("query_vars"))
    c = np.zeros(n)
    for i, v in ld("objective_function").items():
        c[int(i)] = v
    rows = [(r["variables"], np.inf) for r in ld("shannon_optimized")] + [
        (r["variables"], r["rhs"]) for r in ld("query_stats_ineq")
    ]
    A = np.zeros((len(rows), n))
    hi = np.array([u for _, u in rows], dtype=float)
    for k, (r, _) in enumerate(rows):
        for i, v in r.items():
            A[k, int(i)] = v
    fin = np.isfinite(hi)
    res = linprog(
        -c,
        A_ub=np.vstack([A[fin], -A]),
        b_ub=np.concatenate([hi[fin], np.zeros(len(rows))]),
        bounds=(0, None),
        method="highs",
    )
    if res.status != 0:
        return math.nan
    return float(-res.fun)
