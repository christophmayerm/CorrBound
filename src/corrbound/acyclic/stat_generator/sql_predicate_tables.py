"""
sql_queries.py

Functions for generating SQL queries for Lp-norm computations.
"""

from typing import Any

from duckdb import DuckDBPyConnection

from corrbound.config.corrbound_config import CorrBoundConfig
from .sql_utils import SqlCommand
from .hierarchical_bucket_generator import HierarchicalBucketGenerator


def generate_joined_table_sql(
    fk_table: str,
    pk_table: str,
    fk_col: str,
    pk_col: str,
    fk_join_cols: list[str],
    pk_pred_cols: list[str],
) -> list[SqlCommand]:
    """
    This function is for creating the fk-pk join tables.
    Returns structured commands for:
      1) Possibly dropping the existing joined table
      2) Creating the joined table by left-joining FK->PK
    """
    joined_table_name = f"{fk_table}_{fk_col}_{pk_col}_{pk_table}"
    commands: list[SqlCommand] = []

    # Possibly drop the table if it exists
    drop_sql = f"DROP TABLE IF EXISTS {joined_table_name};"
    commands.append({"sql": drop_sql, "tag": "DROP_TEMP_TABLE"})

    # Format column selections
    fk_relation_columns = ", ".join([f"{fk_table}.{col} AS {col}" for col in fk_join_cols])
    pk_relation_columns = ", ".join([f"{pk_table}.{col} AS {pk_table}_{col}" for col in pk_pred_cols])

    # Create the joined table
    create_sql = f"""
-- Create table {joined_table_name} (FK->PK join)
CREATE TABLE {joined_table_name} AS
SELECT
    {fk_relation_columns},
    {pk_relation_columns}
FROM {fk_table}
JOIN {pk_table}
  ON {fk_table}.{fk_col} = {pk_table}.{pk_col}
;
""".strip()

    commands.append({"sql": create_sql, "tag": "JOIN_FKPK"})
    return commands


def generate_mcv_table_sql(table_name: str, pred_col: str, cfg: CorrBoundConfig) -> list[SqlCommand]:
    """
    Create a temp table for top MCVs of (table_name.pred_col).
    Includes an auto-generated mcv_id column.
    """
    mcv_table_name = f"{table_name}_{pred_col}_mcv"
    commands: list[SqlCommand] = []

    # Possibly drop the table if it exists
    drop_sql = f"DROP TABLE IF EXISTS {mcv_table_name};"
    commands.append({"sql": drop_sql, "tag": "DROP_TEMP_TABLE"})

    # Create the MCV table with a unique mcv_id
    create_sql = f"""
-- Create MCV table for {table_name}.{pred_col}, with a unique mcv_id
CREATE TABLE {mcv_table_name} AS
WITH base AS (
    SELECT {pred_col}, COUNT(*) AS freq
    FROM {table_name}
    WHERE {pred_col} IS NOT NULL
    GROUP BY {pred_col}
    ORDER BY freq DESC
    LIMIT {cfg.num_mcvs}
)
SELECT
    ROW_NUMBER() OVER (ORDER BY freq DESC) AS mcv_id,
    {pred_col},
    freq
FROM base;
""".strip()

    commands.append({"sql": create_sql, "tag": "CREATE_MCV_TABLE"})
    return commands


def generate_histogram_table_sql(
    con: DuckDBPyConnection, table_name: str, pred_col: str, data_type: str, cfg: CorrBoundConfig
) -> list[SqlCommand]:
    """
    Generate a 'histogram' table with hierarchical bucket boundaries
    for range queries.
    """
    if data_type == "int":
        data_type = "INT"
    elif data_type == "float":
        data_type = "FLOAT"
    elif data_type == "str":
        data_type = "TEXT"
    elif data_type == "date":
        data_type = "DATETIME"
    else:
        raise ValueError(f"Unknown data type: {data_type}")

    # load data
    if data_type == "DATETIME":
        data = con.execute(
            f"SELECT CAST(epoch({pred_col}) AS INT) FROM {table_name} WHERE {pred_col} IS NOT NULL ORDER BY {pred_col}"
        ).fetchall()
    else:
        data = con.execute(
            f"SELECT DISTINCT {pred_col} FROM {table_name} WHERE {pred_col} IS NOT NULL ORDER BY {pred_col}"
        ).fetchall()
    data = [row[0] for row in data]

    print(f"Histogram for {table_name}.{pred_col}")
    # print(data)

    hbg = HierarchicalBucketGenerator(data, num_bins=cfg.num_buckets)
    hierarchical_buckets = hbg.generate_buckets()

    histogram_table_name = f"{table_name}_{pred_col}_histogram"
    create_histogram_table_sql = f"""
DROP TABLE IF EXISTS {histogram_table_name};
CREATE TABLE {histogram_table_name} (
    bucket_id   INT NOT NULL,
    layer       INT NOT NULL,
    lower_bound {data_type},
    upper_bound {data_type},
    bucket_type TEXT
);
""".strip()

    processed_hierarchical_buckets: list[tuple[int | str | float | None, int | str | float | None, int, str]] = []
    # lower bound or upper bound can be None
    # if they are None, we need to convert them to NULL
    # if they are not None, we need to convert them to the data type
    for lower_bound, upper_bound, layer, bucket_type in hierarchical_buckets:
        # print(f"lower_bound: {lower_bound}, upper_bound: {upper_bound}, layer: {layer}, bucket_type: {bucket_type}")

        if lower_bound is None:
            lower_bound = "NULL"
        else:
            if data_type == "DATETIME":
                lower_bound = f"to_timestamp({lower_bound})"
            elif data_type == "TEXT":
                lower_bound = f"'{lower_bound}'"

        if upper_bound is None:
            upper_bound = "NULL"
        else:
            if data_type == "DATETIME":
                upper_bound = f"to_timestamp({upper_bound})"
            elif data_type == "TEXT":
                upper_bound = f"'{upper_bound}'"

        processed_hierarchical_buckets.append((lower_bound, upper_bound, layer, bucket_type))

    insert_histogram_table_sql = f"""
INSERT INTO {histogram_table_name} (bucket_id, layer, lower_bound, upper_bound, bucket_type)
VALUES {", ".join([f"({i}, {layer}, {lower_bound}, {upper_bound}, '{bucket_type}')" for i, (lower_bound, upper_bound, layer, bucket_type) in enumerate(processed_hierarchical_buckets)])}
;
    """
    #
    #     # Create a mapping of pred_col to bucket_id
    #     # this temp table might be reused for other queries
    #     bucket_mapping_table_name = f"{histogram_table_name}_bucket_mapping"
    #
    #     create_bucket_mapping_sql = f"""
    # DROP TABLE IF EXISTS {bucket_mapping_table_name};
    # CREATE TEMP TABLE {bucket_mapping_table_name} AS
    # WITH distinct_pred_col AS (
    #     SELECT DISTINCT {pred_col} FROM {table_name}
    # )
    # SELECT
    #     {pred_col},
    #     bucket_id
    # FROM distinct_pred_col CROSS JOIN {histogram_table_name} h
    # WHERE (h.lower_bound IS NULL OR {pred_col} >= h.lower_bound)
    # AND (h.upper_bound IS NULL OR {pred_col} <= h.upper_bound)
    # ;
    # """.strip()

    return [
        {"sql": create_histogram_table_sql, "tag": "CREATE_HISTOGRAM_TABLE"},
        {"sql": insert_histogram_table_sql, "tag": "CREATE_HISTOGRAM_TABLE"},
        # {"sql": create_bucket_mapping_sql, "tag": "CREATE_BUCKET_MAPPING_TABLE"},
    ]
