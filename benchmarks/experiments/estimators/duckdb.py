import re
from duckdb import DuckDBPyConnection


def get_estimated_cardinality(con: DuckDBPyConnection, sql_query: str) -> int:
    ugly_string = con.sql(sql_query).explain()
    # print(ugly_string)

    # extracting the numbers next to "EC:" --> estimated cardinality
    estimated_cardinalities = re.findall(r"EC:\s(\d+)", ugly_string)
    if len(estimated_cardinalities) > 0:
        total_estimated_cardinality = int(estimated_cardinalities[0])
    else:
        total_estimated_cardinality = 0
    return total_estimated_cardinality
