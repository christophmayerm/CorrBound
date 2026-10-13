import re
from functools import lru_cache

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.utils.types import DotProdStats

from corrbound.config.paths import CorrBoundPaths

import pandas as pd


def get_aliases_from_sql(sub_query_sql: str) -> list[str]:
    """
    Get the aliases from the sql query.
    """
    # use regex to read the "table as alias" from the sql query
    # in FROM clause
    # e.g., SELECT COUNT(*) FROM users as u, badges as b WHERE b.UserId= u.Id AND u.UpVotes>=0;
    # should return ["u", "b"]
    pattern = r"FROM\s+(.*?)\s+WHERE"
    match = re.search(pattern, sub_query_sql)
    if match:
        from_clause = match.group(1)
        tables = from_clause.split(",")
        aliases = []
        for table in tables:
            # Extract the alias part after "as"
            table_parts = table.strip().split(" AS ")
            if len(table_parts) > 1:
                aliases.append(table_parts[1].strip())
        return [alias.upper() for alias in aliases]
    return []


def get_pool_ids_from_join_graph(aliases: list[str], join_graph: JoinGraph) -> list[list[int]]:
    """
    Get the pool IDs for the given aliases from the join graph.
    """
    pool_ids: list[list[int]] = []
    for alias in aliases:
        # Assuming join_graph has a method to get pool_id for an alias
        pool_ids.append(join_graph.join_pool_alias_map[alias.upper()])
    return pool_ids


@lru_cache(maxsize=None)
def _load_sub_queries(benchmark_name: str) -> list[tuple[int, str]]:
    """(1-based query id, sub-query SQL) for every connected sub-query, in the order used by the
    UCISketch sub-query estimates (row i of the list <-> "<bench>_sub-<i+1>" in the precomputed CSVs).

    Reads the paper-era file output/workloads/<bench>/sub_plan_queries/<bench>_sub_queries.sql
    ("SQL||0-based query id" per line) if present, otherwise the shipped workload
    benchmarks/workloads/<bench>/<bench>_subqueries.csv (QueryID|Tables|SQL). Both list the same
    sub-queries in the same order (verified for all 696 JOBlight and 2577 STATS sub-queries).
    """
    sql_file = CorrBoundPaths.OUTPUT_DIR / "workloads" / benchmark_name / "sub_plan_queries" / f"{benchmark_name}_sub_queries.sql"
    if sql_file.exists():
        out: list[tuple[int, str]] = []
        with open(sql_file, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                parts = line.strip().split("||")
                assert len(parts) == 2
                out.append((int(parts[1]) + 1, parts[0]))
        return out
    csv_file = CorrBoundPaths.WORKLOADS_DIR / benchmark_name / f"{benchmark_name}_subqueries.csv"
    df = pd.read_csv(csv_file, sep="|")
    return [(int(q), str(sql)) for q, sql in zip(df["QueryID"], df["SQL"])]


@lru_cache(maxsize=None)
def _load_uci_sketch_csv(file_name: str) -> pd.DataFrame:
    return pd.read_csv(CorrBoundPaths.OUTPUT_DIR / "uci_sketches_precomputed" / file_name)


def fetch_uci_sketch_estimates(
    benchmark_name: str, query_id: int, join_graph: JoinGraph, bin_number: int, num_relations: int
) -> tuple[DotProdStats, float]:
    """
    Fetch the UCI sketch estimates for the given query.
    Input:
        join_graph: JoinGraph
    Output:
        DotProdStats
    """
    # 1. find the subquery sqls for the given query
    # read this from the workloads dir
    relevant_sub_queries: list[tuple[int, str]] = [
        (sub_query_id, sql)
        for sub_query_id, (this_query_id, sql) in enumerate(_load_sub_queries(benchmark_name), start=1)
        if this_query_id == query_id
    ]

    # 2. for each subquery sql, get all the aliases
    # get their pool_ids from the join_graph
    # assert all aliases have the same pool_id
    # if not, then skip this subquery
    dot_prod_stats: DotProdStats = []
    estimation_time: float = 0

    # print(f"relevant_sub_queries: {relevant_sub_queries}")
    # print(f"join_graph: {join_graph}")

    # the first column is the subquery sql
    for subquery_id, sub_query_sql in relevant_sub_queries:
        aliases = get_aliases_from_sql(sub_query_sql)
        # print(f"aliases: {aliases}")

        if len(aliases) > num_relations:
            continue

        pool_ids = get_pool_ids_from_join_graph(aliases, join_graph)
        # print(f"pool_ids: {pool_ids}")

        # the intersection of the pool_ids should be only one element
        pool_id_intersection = set(pool_ids[0]).intersection(*pool_ids[1:])
        if len(pool_id_intersection) != 1:
            continue
        pool_id = pool_id_intersection.pop()

        #         # flatten the pool_ids
        #         flat_pool_ids = [item for sublist in pool_ids for item in sublist]
        #         # print(f"flat_pool_ids: {flat_pool_ids}")
        #
        #         # assert all pool_ids are the same
        #         if len(set(flat_pool_ids)) != 1:
        #             continue
        #         pool_id = flat_pool_ids[0]

        # 3. get the estimate for this subquery
        benchmark_map = {"joblight": "job_light_sub", "stats": "stats_sub"}
        # from the precomputed uci_sketch_estimates dir
        subquery_id = f"{benchmark_map[benchmark_name]}-{subquery_id}"
        uci_sketch_estimates_df = _load_uci_sketch_csv(f"{benchmark_map[benchmark_name]}_bin_{bin_number}_medians_5.csv")
        # print(
        #     f"uci_sketch_estimates_dir: {uci_sketch_estimates_dir}, subquery_id: {subquery_id}, bin_number: {bin_number}"
        # )
        # print(f"uci_sketch_estimates_df: {uci_sketch_estimates_df}")

        this_row = uci_sketch_estimates_df[
            (uci_sketch_estimates_df["query"] == subquery_id) & (uci_sketch_estimates_df["bins"] == bin_number)
        ]
        # print(f"this_row: {this_row}")
        # get the estimate for this subquery
        estimate: int = int(this_row["estimate"].values[0])

        estimation_time += float(this_row["init_time"].values[0])
        estimation_time += float(this_row["stream_time"].values[0])
        estimation_time += float(this_row["inference_time"].values[0])

        # print(f"{subquery_id} {bin_number}: {estimate} | {aliases}")
        if estimate <= 0:
            continue

        dot_prod_stats.append((pool_id, aliases, estimate))

    # print(f"dot_prod_stats: {dot_prod_stats}")

    return dot_prod_stats, estimation_time
