"""
sql_utils.py

Utility functions for SQL generation.
"""

from typing import TypedDict

from corrbound.config.corrbound_config import CorrBoundConfig


class SqlCommand(TypedDict):
    """Type for SQL commands with tags."""

    sql: str
    tag: str


def maybe_drop_temp_table_sql(table_name: str) -> list[SqlCommand]:
    """
    If drop_temp_tables is True, return a command to drop the table. Otherwise empty.
    We'll return a list of command dicts so it's consistent with the rest of the code.
    """
    return [{"sql": f"DROP TABLE IF EXISTS {table_name};", "tag": "DROP_TEMP_TABLE"}]


def lp_select_expressions(p_list: list[int], cfg: CorrBoundConfig) -> list[str]:
    """
    Returns a list of SELECT expressions for computing Lp norms over 'deg'.
    For example: ["COUNT(*) AS l0", "SUM(POWER(deg,1)) AS l1", "MAX(deg) AS l_inf"]
    but only includes l0 if cfg.include_l0 is True, and l_inf if cfg.include_l_inf.
    """
    select_exprs: list[str] = []

    # l0 => COUNT(*)
    # only if include_l0 is True
    if cfg.include_l0 and 0 in p_list:
        # if p_list has 0, we'll do l0 here
        select_exprs.append("COUNT(*) AS l0")

    # Summation of deg^p for p>0
    for p in p_list:
        if p == 0:
            # skip it if we already included l0 above
            # or if p=0 is not in p_list (some code includes it by default).
            continue
        select_exprs.append(f"SUM(POWER(deg, {p})) AS l{p}")

    # l_inf => MAX(deg)
    if cfg.include_l_inf:
        select_exprs.append("MAX(deg) AS l_inf")

    return select_exprs


def lp_insert_column_list(p_list: list[int], cfg: CorrBoundConfig) -> str:
    """
    Return the CSV string for the columns we will INSERT into norms(...),
    matching the order of _lp_select_expressions().
    e.g. "l0, l1, l2, ..., l10, l_inf" (conditionally including l0, l_inf).
    """
    # We'll use the same logic as above, but just want the names, not the expressions
    col_names: list[str] = []
    if cfg.include_l0 and 0 in p_list:
        col_names.append("l0")
    for p in p_list:
        if p == 0:
            continue
        col_names.append(f"l{p}")
    if cfg.include_l_inf:
        col_names.append("l_inf")
    return ", ".join(col_names)


def corr_norms_select_expressions(max_p: int) -> list[str]:
    """
    Returns a list of SELECT expressions for computing the correlation norms.
    combinations of [1..max_p] x [1..max_p]
    Example:
    SUM(POWER(jv1_count.cnt, 1) * POWER(jv2_count.cnt, 1)) AS corr_1_1,
    SUM(POWER(jv1_count.cnt, 1) * POWER(jv2_count.cnt, 2)) AS corr_1_2,
    SUM(POWER(jv1_count.cnt, 2) * POWER(jv2_count.cnt, 1)) AS corr_2_1,
    SUM(POWER(jv1_count.cnt, 2) * POWER(jv2_count.cnt, 2)) AS corr_2_2,
    ...
    """
    select_exprs: list[str] = []

    for p in range(1, max_p + 1):
        for q in range(1, max_p + 1):
            select_exprs.append(f"SUM(POWER(jv1_count.cnt, {p}) * POWER(jv2_count.cnt, {q})) AS corr_{p}_{q}")

    return select_exprs


def corr_norms_col_names(max_p: int) -> list[str]:
    """
    Returns a list of column names for the correlation norms.
    Example:
    corr_1_1,
    corr_1_2,
    corr_2_1,
    corr_2_2,
    ...
    """
    col_names: list[str] = []

    for p in range(1, max_p + 1):
        for q in range(1, max_p + 1):
            col_names.append(f"corr_{p}_{q}")

    return col_names


def mcv_corr_norms_select_expressions(max_p: int, is_max: bool = True) -> list[str]:
    """
    Max clauses:
    MAX(corr_1_1) AS max_corr_1_1,
    MAX(corr_1_2) AS max_corr_1_2,
    MAX(corr_2_1) AS max_corr_2_1,
    MAX(corr_2_2) AS max_corr_2_2,
    ...
    """
    select_exprs: list[str] = []

    for p in range(1, max_p + 1):
        for q in range(1, max_p + 1):
            if is_max:
                select_exprs.append(f"MAX(corr_{p}_{q}) AS corr_{p}_{q}")
            else:
                select_exprs.append(f"MIN(corr_{p}_{q}) AS corr_{p}_{q}")

    return select_exprs


def corr_norms_col_defs(max_p: int) -> list[str]:
    """
    Returns a list of column names for the correlation norms.
    Example:
    corr_1_1 DOUBLE,
    corr_1_2 DOUBLE,
    corr_2_1 DOUBLE,
    corr_2_2 DOUBLE,
    ...
    """
    col_names: list[str] = []

    for p in range(1, max_p + 1):
        for q in range(1, max_p + 1):
            col_names.append(f"corr_{p}_{q} DOUBLE")

    return col_names
