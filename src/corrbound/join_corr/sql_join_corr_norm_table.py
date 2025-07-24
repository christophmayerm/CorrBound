from corrbound.acyclic.stat_generator.sql_utils import SqlCommand, corr_norms_col_defs
from corrbound.config.corrbound_config import CorrBoundConfig


def create_join_corr_norms_table_if_not_exists(cfg: CorrBoundConfig) -> SqlCommand:
    """
    Create a table 'corr_norms' that includes corr_1_1, corr_2_2, corr_3_3, ...
    """
    # create a list of columns for norms of pq pairs
    corr_norm_cols: str = ",\n    ".join(corr_norms_col_defs(max_p=cfg.p_max))

    name_sql: str = """
    relation_name TEXT NOT NULL,
    join_var1_name TEXT NOT NULL,
    join_var2_name TEXT NOT NULL,
    aggregator_name TEXT NOT NULL,
    pred_col_name TEXT,
    pk_relation_name TEXT,
    fk_join_var_name TEXT,
    pk_join_var_name TEXT,
    pred_value_id INTEGER,
    """

    create_sql = f"""
DROP TABLE IF EXISTS corr_norms;
CREATE TABLE corr_norms (
    {name_sql}
    {corr_norm_cols}
);
    """.strip()

    return {"sql": create_sql, "tag": "CREATE_CORR_NORM_TABLE"}
