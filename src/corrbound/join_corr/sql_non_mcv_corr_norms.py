from corrbound.acyclic.stat_generator.sql_utils import (
    SqlCommand,
    corr_norms_select_expressions,
    mcv_corr_norms_select_expressions,
)
from corrbound.config.corrbound_config import CorrBoundConfig


def non_mcv_agg_sql(
    joined_table_name: str,  # if is_fk_pk_join, this is the joined table name, else this is the rel_name
    rel_name: str,
    jv1: str,
    jv2: str,
    aggregator_type: str,
    cfg: CorrBoundConfig,
    mcv_table_name: str,
    pk_pred_col: str,
    is_fk_pk_join: bool = False,
    fk_rel: str | None = None,
    pk_rel: str | None = None,
    fk_col: str | None = None,
    pk_col: str | None = None,
) -> SqlCommand:
    """
    Returns a single command that does an INSERT INTO norms(...) statement
    """
    # build the SELECT expression for Lp terms
    select_exprs = corr_norms_select_expressions(max_p=cfg.p_max)
    select_clause = ",\n    ".join(select_exprs)

    tag_val = aggregator_type

    relation_name: str = fk_rel if fk_rel is not None else rel_name
    fk_join_var_name: str = "NULL" if fk_col is None else f"'{fk_col}'"
    pk_join_var_name: str = "NULL" if pk_col is None else f"'{pk_col}'"
    pk_relation_name: str = "NULL" if pk_rel is None else f"'{pk_rel}'"

    join_table_pk_pred_col = f"{pk_rel}_{pk_pred_col}" if is_fk_pk_join else pk_pred_col

    placeholders_select_sql = f"""
    '{relation_name}' AS relation_name,
    '{jv1}' AS join_var1_name,
    '{jv2}' AS join_var2_name,
    '{aggregator_type}' AS aggregator_name,
    '{pk_pred_col}' AS pred_col_name,
    {fk_join_var_name} AS fk_join_var_name,
    {pk_relation_name} AS pk_relation_name,
    {pk_join_var_name} AS pk_join_var_name,
    """.strip()

    # MAX clause
    # MAX(corr_1_1) AS max_corr_1_1, ...
    max_clause = ", ".join(mcv_corr_norms_select_expressions(max_p=cfg.p_max))

    # first filter the table by MCV
    compute_norms_sql = f"""
    WITH
        non_mcv_table AS (
            SELECT
                {joined_table_name}.{join_table_pk_pred_col} AS non_mcv_value,
                {joined_table_name}.{jv1} AS {jv1},
                {joined_table_name}.{jv2} AS {jv2},
            FROM {joined_table_name}
            LEFT JOIN {mcv_table_name} mcvt ON {joined_table_name}.{join_table_pk_pred_col} = mcvt.{pk_pred_col}
            WHERE mcvt.mcv_id IS NULL
        ),
        jv1_count AS (
            SELECT
                non_mcv_value,
                {jv1} AS {jv1},
                COUNT(*) AS cnt
            FROM non_mcv_table
            GROUP BY non_mcv_value, {jv1}
        ),
        jv2_count AS (
            SELECT
                non_mcv_value,
                {jv2} AS {jv2},
                COUNT(*) AS cnt
            FROM non_mcv_table
            GROUP BY non_mcv_value, {jv2}
        ),
        corr_per_non_mcv_value AS (
            SELECT
                {select_clause}
            FROM non_mcv_table R
            JOIN 
                jv1_count ON R.non_mcv_value = jv1_count.non_mcv_value AND R.{jv1} = jv1_count.{jv1}
            JOIN 
                jv2_count ON R.non_mcv_value = jv2_count.non_mcv_value AND R.{jv2} = jv2_count.{jv2}
            GROUP BY 
                R.non_mcv_value
        )
        SELECT
            {placeholders_select_sql}
            NULL AS pred_value_id,
            {max_clause}
        FROM
            corr_per_non_mcv_value
    """.strip()

    insert_sql = f"""
INSERT INTO corr_norms BY NAME 
    {compute_norms_sql}
;
""".strip()

    return {"sql": insert_sql, "tag": tag_val}
