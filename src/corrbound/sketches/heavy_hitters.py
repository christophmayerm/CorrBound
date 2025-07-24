import json

from corrbound.config.benchmark_schema import BenchmarkSchema
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager


def generate_heavy_hitters_sql(benchmark_schema: BenchmarkSchema, k: int) -> list[str]:
    """
    Generate SQL queries to find heavy hitters for each join pool.

    Args:
        json_config (str or dict): JSON configuration as string or dict
        k (int): Number of heavy hitters to identify
        schema_name (str, optional): Database schema name to prefix table names

    Returns:
        list: List of SQL queries, one for each join pool
    """

    join_pools = benchmark_schema.get("join_pools", [])
    sql_queries: list[str] = []

    for i, join_pool in enumerate(join_pools):
        # Create CTE for each relation in the join pool
        cte_statements: list[str] = []
        union_statements: list[str] = []
        relation_counts: list[str] = []

        for item in join_pool:
            relation = item["relation"]
            join_variable = item["join_variable"]

            # Format table name with schema if provided
            table_name = relation

            # Create CTE for this relation - filter out NULLs
            cte_name = f"{relation.lower()}_freq"
            cte_sql = f"""
{cte_name} AS (
    SELECT {join_variable} as id, COUNT(*) as frequency
    FROM {table_name}
    WHERE {join_variable} IS NOT NULL
    GROUP BY {join_variable}
    ORDER BY frequency DESC
    LIMIT {k * 3}  -- Get more candidates to ensure we have enough after filtering
)"""
            cte_statements.append(cte_sql)

            # Add to UNION ALL statement
            union_statements.append(f"SELECT id, frequency, '{relation}' as relation FROM {cte_name}")

            # Add to relation count CTE
            relation_counts.append(f"SELECT id FROM {cte_name}")

        # Build the complete SQL query with relation count filtering
        sql = f"""-- Heavy hitters for Join Pool {i+1}
WITH 
{','.join(cte_statements)},

-- Combine all candidates
all_candidates AS (
    {' UNION ALL '.join(union_statements)}
),

-- Count distinct relations for each ID
relation_counts AS (
    SELECT id, COUNT(DISTINCT relation) as relation_count
    FROM all_candidates
    GROUP BY id
),

-- Get the maximum frequency for each ID
max_frequencies AS (
    SELECT a.id, MAX(a.frequency) as max_freq
    FROM all_candidates a
    JOIN relation_counts r ON a.id = r.id
    WHERE r.relation_count >= {2}  -- Only IDs that appear in multiple relations
    GROUP BY a.id
)

-- Select the final top {k}
SELECT id
FROM max_frequencies
ORDER BY max_freq DESC
LIMIT {k};
"""
        sql_queries.append(sql)

    return sql_queries


def get_heavy_hitters(benchmark_schema: BenchmarkSchema, db_manager: DatabaseManager, k: int) -> list[set[int]]:
    sql_queries = generate_heavy_hitters_sql(benchmark_schema, k)
    con = db_manager.create_or_load_db(read_only=False)

    # for sql in sql_queries:
    #     print(sql)
    #     print("-" * 80)

    res_list: list[set[int]] = []
    # execute the queries
    for sql in sql_queries:
        res = con.sql(sql).fetchall()
        res_list.append(set([row[0] for row in res]))
    con.close()

    return res_list


def main():
    # Example usage
    json_str = """
    {
      "join_pools": [
        [
          { "relation": "POSTS", "join_variable": "ID" },
          { "relation": "POSTLINKS", "join_variable": "POSTID" },
          { "relation": "POSTHISTORY", "join_variable": "POSTID" },
          { "relation": "COMMENTS", "join_variable": "POSTID" },
          { "relation": "VOTES", "join_variable": "POSTID" },
          { "relation": "TAGS", "join_variable": "EXCERPTPOSTID" }
        ],
        [
          { "relation": "USERS", "join_variable": "ID" },
          { "relation": "BADGES", "join_variable": "USERID" },
          { "relation": "COMMENTS", "join_variable": "USERID" },
          { "relation": "POSTHISTORY", "join_variable": "USERID" },
          { "relation": "VOTES", "join_variable": "USERID" },
          { "relation": "POSTS", "join_variable": "OWNERUSERID" }
        ],
        [
          { "relation": "POSTS", "join_variable": "ID" },
          { "relation": "POSTLINKS", "join_variable": "RELATEDPOSTID" }
        ]
      ]
    }
    """

    # Set your parameters here
    k = 100  # Number of heavy hitters
    schema_name = None  # Set to None if no schema, or provide schema name

    # Generate SQL queries
    sql_queries = generate_heavy_hitters_sql(json_str, k, schema_name)

    # Print or save the generated SQL
    for i, sql in enumerate(sql_queries):
        print(f"\n\n{'='*80}\nSQL for Join Pool {i+1}:\n{'='*80}\n")
        print(sql)

        # Optionally save to files
        # with open(f"heavy_hitters_join_pool_{i+1}.sql", "w") as f:
        #     f.write(sql)


if __name__ == "__main__":
    main()
