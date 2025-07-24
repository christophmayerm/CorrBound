from corrbound.config.corrbound_config import CorrBoundConfig


def create_norms_table_if_not_exists(cfg: CorrBoundConfig):
    """
    Create a table 'norms' that includes l0..l_p..l_inf columns
    depending on cfg.include_l0, cfg.include_l_inf, cfg.p_min, cfg.p_max, etc.
    """
    # For example, if you want columns from p = 0..p_max:
    # But only if cfg.include_l0 is True.
    # And also conditionally l_inf if cfg.include_l_inf is True.

    col_defs = []
    for p in range(cfg.p_min, cfg.p_max + 1):
        col_defs.append(f"l{p} DOUBLE")
    if cfg.include_l_inf:
        col_defs.append("l_inf DOUBLE")

    lp_norm_cols = ",\n    ".join(col_defs)

    create_sql = f"""
DROP TABLE IF EXISTS norms;
CREATE TABLE norms (
    relation_id   INTEGER NOT NULL, 
    join_var_id        INTEGER NOT NULL,
    aggregator_id INTEGER NOT NULL,
    pred_col_id        INTEGER,
    pred_value_id      INTEGER,
    {lp_norm_cols}
);
    """.strip()

    return {"sql": create_sql, "tag": "CREATE_NORM_TABLE"}


def generate_sm_commands(config: CorrBoundConfig):

    select_clause = [f"SUM(POWER(deg,{p})) AS l{p}" for p in range(1, config.p_max + 1)]
    if config.include_l_inf:
        select_clause.append("MAX(deg) AS l_inf")
    select_clause = ", ".join(select_clause)

    lp_cols = [f"l{p}" for p in range(1, config.p_max + 1)]
    if config.include_l_inf:
        lp_cols.append("l_inf")
    lp_cols = ", ".join(lp_cols)

    # put the constants in the SQL
    relation_id = 0
    join_var_id = 0
    aggregator_id = 0
    pred_col_id = 0
    pred_value_id = 0

    cmds = []

    cmds.append(create_norms_table_if_not_exists(config))

    two_cols = ["SOURCE", "TARGET"]
    for col in two_cols:

        # create the degree sequence table
        sql = f"""
    DROP TABLE IF EXISTS degree_sequence;
    CREATE TEMP TABLE degree_sequence AS 
    SELECT {col}, COUNT(*) AS deg
    FROM edge
    GROUP BY {col}"""
        cmds.append({"sql": sql, "tag": "BASE"})

        # compute the full relation norms
        sql = f"""
    INSERT INTO norms(relation_id, join_var_id, aggregator_id, pred_col_id, pred_value_id, {lp_cols})
    SELECT 
        {relation_id},
        {join_var_id},
        {aggregator_id},
        NULL,
        NULL,
        {select_clause} 
    FROM degree_sequence;
    """.strip()
        cmds.append({"sql": sql, "tag": "BASE"})

    # create the joined table
    sql = f"""
DROP TABLE IF EXISTS joined;
CREATE TEMP TABLE joined AS 
SELECT edge.SOURCE, edge.TARGET, v1.label AS SOURCE_LABEL, v2.label AS TARGET_LABEL FROM edge
JOIN vertex v1 ON edge.SOURCE = v1.id
JOIN vertex v2 ON edge.TARGET = v2.id
"""
    cmds.append({"sql": sql, "tag": "MCV"})

    # create the degree sequence table with MCV rows
    sql = f"""
DROP TABLE IF EXISTS degree_sequence_mcv;
CREATE TEMP TABLE degree_sequence_mcv AS 
SELECT 
    joined.SOURCE,
    joined.TARGET,
    joined.SOURCE_LABEL,
    joined.TARGET_LABEL,
    COUNT(*) AS deg
FROM joined
GROUP BY joined.SOURCE, joined.TARGET, joined.SOURCE_LABEL, joined.TARGET_LABEL
;
""".strip()
    cmds.append({"sql": sql, "tag": "MCV"})

    # compute the MCV norms
    two_cols = ["SOURCE", "TARGET"]
    for col in two_cols:

        # compute the full relation norms
        sql = f"""
    INSERT INTO norms(relation_id, join_var_id, aggregator_id, pred_col_id, pred_value_id, {lp_cols})
    SELECT 
        {relation_id},
        {join_var_id},
        {aggregator_id},
        SOURCE_LABEL AS pred_col_id,
        TARGET_LABEL AS pred_value_id,
        {select_clause} 
    FROM degree_sequence_mcv
    GROUP BY {col}, SOURCE_LABEL, TARGET_LABEL
    """.strip()
        cmds.append({"sql": sql, "tag": "MCV"})

    return cmds
