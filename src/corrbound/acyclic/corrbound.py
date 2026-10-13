import json
import os
import re
import time

import pandas as pd
from duckdb import DuckDBPyConnection

from corrbound.acyclic.dot_prod_stat_fetcher.dot_prod import compute_vDSB
from corrbound.acyclic.join_graph.sql_parser import parse_sql_query_to_join_graph
from corrbound.config.benchmark_schema import BenchmarkSchema, load_benchmark_schema
from corrbound.config.corrbound_config import CorrBoundConfig

from corrbound.acyclic.stat_fetcher.main import fetch_statistics_for_query
from corrbound.acyclic.stat_generator.main import create_corrbound_statistics
from corrbound.config.paths import CorrBoundPaths
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
from corrbound.join_corr.join_corr_stats_generator import create_join_corr_norms
from corrbound.join_corr.sql_corr_norms_fetcher import fetch_corr_norms
# NOTE: corrbound.sketches (needs torch) is imported lazily, only when CORRBOUND_MODE=sketches

try:
    if os.environ.get("CORRBOUND_MODE") is not None:
        if os.environ.get("CORRBOUND_MODE") == "tensor":
            pass
        elif os.environ.get("CORRBOUND_MODE") == "sketches":
            from corrbound.sketches.three_way_joins import ThreeWayJoinSketch
            from corrbound.sketches.two_way_joins import TwoWayJoinSketch
except:
    print("No mode selected")
    exit()

from corrbound.solver.main import run_solver
from corrbound.tensor.tensor import CompressedTensor
from corrbound.uci_sketches.fetch_uci_sketch_estimates import fetch_uci_sketch_estimates
from corrbound.utils.types import CorrStats, DotProdStats


def _add_count_to_distinct(sql_query: str) -> str:
    # Regular expression to match SELECT DISTINCT(...) pattern
    pattern = r"SELECT\s+DISTINCT\s*\((.*?)\)"

    # Function to replace the matched pattern
    def replace_with_count(match: re.Match[str]) -> str:
        distinct_content = match.group(1)
        return f"SELECT COUNT(DISTINCT({distinct_content}))"

    # Use re.sub to replace the pattern in the SQL query
    modified_query = re.sub(pattern, replace_with_count, sql_query, flags=re.IGNORECASE)

    return modified_query


class CorrBound:

    def __init__(self, config: CorrBoundConfig):
        self.config: CorrBoundConfig = config
        self.benchmark_schema: BenchmarkSchema = load_benchmark_schema(config)
        self.db_manager: DatabaseManager = DatabaseManager(self.benchmark_schema)

        if os.environ.get("CORRBOUND_MODE") == "tensor":
            self.tensor: CompressedTensor = CompressedTensor(self.benchmark_schema, self.db_manager)
        elif os.environ.get("CORRBOUND_MODE") == "sketches":
            self.two_way_join_sketch: TwoWayJoinSketch = TwoWayJoinSketch(self.benchmark_schema, self.db_manager)
            self.three_way_join_sketch: ThreeWayJoinSketch = ThreeWayJoinSketch(self.benchmark_schema, self.db_manager)

    def estimate(
        self,
        input_query_sql: str,
        query_id: int,
        verbose: bool = False,
    ) -> tuple[float, list[tuple[str, int, float, float, float, float]], float]:
        # handle groupby queries
        query_sql = input_query_sql
        if "*" in input_query_sql:  # convert the * to COUNT(*)
            if "COUNT(*)" not in input_query_sql and "count(*)" not in input_query_sql:
                query_sql = input_query_sql.replace("*", "COUNT(*)")
        else:
            assert "DISTINCT" in input_query_sql  # the query must have DISTINCT
        is_groupby_query = "DISTINCT" in query_sql
        if is_groupby_query:
            # replace the DISTINCT(...) with COUNT(DISTINCT(...))
            query_sql = _add_count_to_distinct(query_sql)

        jg = parse_sql_query_to_join_graph(query_sql, self.benchmark_schema)

        # fetch the norm statistics
        statistics = fetch_statistics_for_query(self.config, self.db_manager, jg)

        con: DuckDBPyConnection = self.db_manager.create_or_load_db(read_only=True)
        dot_product_stats: DotProdStats = []
        sketch_errors: list[tuple[str, int, float, float, float, float]] = []
        dot_product_estimation_time: float = 0  # ms

        corr_norms_stats: CorrStats = {}

        if self.config.dot_product_enabled:
            dot_product_stats, _estimation_time = compute_vDSB(
                con,
                jg,
                num_tables=self.config.dot_product_num_tables,
                self_join=self.config.dot_product_self_join,
                pred_computation=self.config.dot_product_pred_computation,
                pred_type=self.config.dot_product_pred_type,
            )
            dot_product_estimation_time += _estimation_time

        elif self.config.sketch_stats_enabled:
            two_way_dot_product_stats, two_way_sketch_errors, _estimation_time = (
                self.two_way_join_sketch.compute_two_way_join_sketch_estimate(jg, compute_true_join_size=False)
            )
            dot_product_stats = dot_product_stats + two_way_dot_product_stats
            sketch_errors = sketch_errors + two_way_sketch_errors
            dot_product_estimation_time += _estimation_time

            three_way_dot_product_stats, three_way_sketch_errors, _estimation_time = (
                self.three_way_join_sketch.compute_three_way_join_sketch_estimate(jg, compute_true_join_size=False)
            )
            dot_product_stats = dot_product_stats + three_way_dot_product_stats
            sketch_errors = sketch_errors + three_way_sketch_errors
            dot_product_estimation_time += _estimation_time

        elif self.config.uci_sketch_enabled:
            dot_product_stats, dot_product_estimation_time = fetch_uci_sketch_estimates(
                self.benchmark_schema["name"],
                query_id,
                jg,
                self.config.uci_sketch_bin_number,
                self.config.uci_sketch_num_tables,
            )
        elif self.config.tensor_enabled:
            dot_product_estimation_time = 0.0
            dot_product_stats, sketch_errors, dot_product_estimation_time = self.tensor.fetch_tensor_estimates(jg)

        if self.config.join_corr_norms_enabled:
            corr_norms_stats = fetch_corr_norms(con, jg, self.config.p_max)

        con.close()

        estimation, _ = run_solver(
            jg, statistics, dot_product_stats, corr_norms_stats, method="berge", demo_mode=False, verbose=verbose, query_id=query_id
        )

        return estimation, sketch_errors, dot_product_estimation_time


def build_corrbound_statistics(config: CorrBoundConfig, recompute_corrbound_statistics: bool = True) -> dict[str, float]:
    """Build LPBound statistics for the given benchmark."""

    times_dict: dict[str, float] = {}
    if recompute_corrbound_statistics:
        _times_dict = create_corrbound_statistics(config)
        # extend the times_dict with the _times_dict
        times_dict.update(_times_dict)

    if config.join_corr_norms_enabled:
        _times_dict = create_join_corr_norms(config)
        # extend the times_dict with the _times_dict
        times_dict.update(_times_dict)

    # add sketch stats
    if os.environ.get("CORRBOUND_MODE") == "sketches":
        if config.sketch_stats_enabled:
            from corrbound.sketches.sketch_stats_generator import generate_sketch_stats

            _times_dict = generate_sketch_stats(config)
            # extend the times_dict with the _times_dict
            times_dict.update(_times_dict)

    return times_dict


def dump_mcvs(con: DuckDBPyConnection, config: CorrBoundConfig):
    benchmark_schema = load_benchmark_schema(config)

    for relation in benchmark_schema["equality_predicate_variables"]:
        for attribute in benchmark_schema["equality_predicate_variables"][relation]:
            sql = f"SELECT mcv_id, {attribute} AS value FROM {relation}_{attribute}_mcv"
            df = con.execute(sql).fetch_df()
            # create the directory if it doesn't exist
            os.makedirs(f"{CorrBoundPaths.OUTPUT_DIR}/statistics", exist_ok=True)
            # dump to csv
            df.to_csv(
                f"{CorrBoundPaths.OUTPUT_DIR}/statistics/{benchmark_schema['name']}_{relation}_{attribute}_mcv.csv",
                index=False,
            )


def dump_histograms(con: DuckDBPyConnection, config: CorrBoundConfig):
    benchmark_schema = load_benchmark_schema(config)
    for relation in benchmark_schema["range_predicate_variables"]:
        for attribute in benchmark_schema["range_predicate_variables"][relation]:
            sql = f"SELECT bucket_id, lower_bound, upper_bound FROM {relation}_{attribute}_histogram"
            df = con.execute(sql).fetch_df()
            # create the directory if it doesn't exist
            os.makedirs(f"{CorrBoundPaths.OUTPUT_DIR}/statistics", exist_ok=True)
            # dump to csv
            df.to_csv(
                f"{CorrBoundPaths.OUTPUT_DIR}/statistics/{benchmark_schema['name']}_{relation}_{attribute}_histogram.csv",
                index=False,
            )
