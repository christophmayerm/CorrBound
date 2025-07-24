from corrbound.acyclic.stat_generator.sql_utils import SqlCommand, corr_norms_col_names, corr_norms_select_expressions
from corrbound.config.corrbound_config import CorrBoundConfig


def no_pred_agg_sql(
    joined_table_name: str,  # if is_fk_pk_join, this is the joined table name, else this is the rel_name
    rel_name: str,
    jv1: str,
    jv2: str,
    aggregator_type: str,
    cfg: CorrBoundConfig,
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

    placeholders_select_sql = f"""
    '{relation_name}' AS relation_name,
    '{jv1}' AS join_var1_name,
    '{jv2}' AS join_var2_name,
    '{aggregator_type}' AS aggregator_name,
    NULL AS pred_col_name,
    NULL AS pred_value_id,
    {fk_join_var_name} AS fk_join_var_name,
    {pk_relation_name} AS pk_relation_name,
    {pk_join_var_name} AS pk_join_var_name,
    """.strip()

    compute_norms_sql = f"""
    WITH
        jv1_count AS (
            SELECT
                {jv1} AS {jv1},
                COUNT(*) AS cnt
            FROM {joined_table_name}
            GROUP BY {jv1}
        ),
        jv2_count AS (
            SELECT
                {jv2} AS {jv2},
                COUNT(*) AS cnt
            FROM {joined_table_name}
            GROUP BY {jv2}
        )
        SELECT
            {placeholders_select_sql}
            {select_clause}
        FROM
            {joined_table_name} AS R
        JOIN
            jv1_count ON R.{jv1} = jv1_count.{jv1}
        JOIN
            jv2_count ON R.{jv2} = jv2_count.{jv2}
    """.strip()

    insert_sql = f"""
INSERT INTO corr_norms BY NAME 
    {compute_norms_sql}
;
""".strip()

    return {"sql": insert_sql, "tag": tag_val}
