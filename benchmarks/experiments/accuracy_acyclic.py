# pyright: reportMissingTypeStubs=false

import json
import os
from duckdb import DuckDBPyConnection
from tqdm import tqdm
import sys
from pathlib import Path

import pandas as pd

# Setup corrbound package imports
project_root = Path(__file__).parent.parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

from corrbound.config.benchmark_schema import BenchmarkSchema, load_benchmark_schema
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager

from benchmarks.experiments.estimators.duckdb import get_estimated_cardinality
from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.config.paths import CorrBoundPaths
from corrbound.acyclic.corrbound import CorrBound, build_corrbound_statistics, dump_histograms, dump_mcvs


def estimation_experiment(config: CorrBoundConfig, verbose: bool = False, override_query_ids: list[int] | None = None):

    benchmark = config.benchmark_name

    estimation_result_path = f"{CorrBoundPaths.RESULTS_DIR}/{config.result_dir}/{benchmark}/"

    if not os.path.exists(estimation_result_path):
        os.makedirs(estimation_result_path)

    # workload file
    workload_file = f"{CorrBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    # read the query from the workload file
    with open(workload_file, "r") as f:
        queries = f.readlines()
    query_ids = range(1, len(queries) + 1)

    if override_query_ids is not None:  # for debugging
        query_ids = override_query_ids

    estimates: list[float] = []
    this_query_ids: list[int] = []
    sketch_errors: list[tuple[str, int, float, float, float, float]] = []
    dot_product_estimation_time: list[float] = []

    corrbound = CorrBound(config)

    for i in tqdm(range(len(query_ids))):
        query_id = query_ids[i]

        this_query_ids.append(query_id)
        query_sql = queries[query_id - 1]

        if override_query_ids is not None:
            print(query_sql)

        print("Query ID: ", query_id)
        print(query_sql)

        # estimation
        this_estimate, this_sketch_errors, this_dot_product_estimation_time = corrbound.estimate(
            input_query_sql=query_sql,
            query_id=query_id,
            verbose=verbose,
        )
        sketch_errors.extend(this_sketch_errors)
        dot_product_estimation_time.append(this_dot_product_estimation_time)

        if override_query_ids is not None:
            print(f"query_id: {query_id}, estimate: {this_estimate}")

        estimates.append(this_estimate)

    result = pd.DataFrame(
        {
            "QueryID": this_query_ids,
            "corrbound_Estimate": estimates,
            "dot_product_estimation_time": dot_product_estimation_time,
        }
    )
    result.to_csv(
        f"{estimation_result_path}/corrbound_{benchmark}_full_estimations.csv",
        index=False,
    )

    # output the sketch errors
    df = pd.DataFrame(
        sketch_errors, columns=["info", "k-way", "sketch_error", "true_join_size", "estimate", "estimate_time_ms"]
    )
    df.to_csv(f"{estimation_result_path}/sketch_errors_{benchmark}.csv", index=False)

    # output the sketch sizes
    sketch_path = f"{CorrBoundPaths.OUTPUT_DIR}/sketches/"
    file_size = 0
    for f_name in ["1", "2", "1_2"]:
        file_path = f"{sketch_path}/{benchmark}_hash_{f_name}_joins.pkl"
        # check
        if os.path.exists(file_path):
            file_size += os.path.getsize(file_path)
    print(f"sketch size: {file_size / 1024 / 1024} MB")
    # output the sketch sizes to a json file
    with open(f"{estimation_result_path}/sketch_sizes_{benchmark}.json", "w") as f:
        json.dump({"sketch_size": file_size / 1024 / 1024}, f)


def estimation_experiment_other_estimators(
    config: CorrBoundConfig,
    estimator_name: str,
):

    benchmark = config.benchmark_name
    estimation_result_path = f"{CorrBoundPaths.RESULTS_DIR}/{config.result_dir}/{benchmark}/"

    if not os.path.exists(estimation_result_path):
        os.makedirs(estimation_result_path)

    # workload file
    workload_file = f"{CorrBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}Queries.sql"
    # read the query from the workload file
    with open(workload_file, "r") as f:
        queries = f.readlines()
    query_ids = range(1, len(queries) + 1)

    schema_data: BenchmarkSchema = load_benchmark_schema(config)
    con: DuckDBPyConnection = DatabaseManager(schema_data).create_or_load_db()

    estimates: list[float] = []
    this_query_ids: list[int] = []

    for i in tqdm(range(len(query_ids))):
        query_id = query_ids[i]

        this_query_ids.append(query_id)
        query_sql = queries[query_id - 1]

        this_estimate = 0
        if estimator_name == "duckdb":
            this_estimate = get_estimated_cardinality(con, query_sql)

        estimates.append(this_estimate)

    result = pd.DataFrame(
        {
            "QueryID": this_query_ids,
            "corrbound_Estimate": estimates,
        }
    )
    result.to_csv(
        f"{estimation_result_path}/{estimator_name}_{benchmark}_full_estimations.csv",
        index=False,
    )


def build_benchmarks():

    for benchmark in ["stats", "joblight", "jobrange", "jobjoin"]:
        # for benchmark in ["stats", "joblight"]:
        corrbound_config = CorrBoundConfig(
            benchmark_name=benchmark,
            sketch_stats_enabled=True,
            dot_product_enabled=False,
            num_mcvs=5000,
            num_buckets=128,
            p_max=10,
        )
        _ = build_corrbound_statistics(corrbound_config)


def estimation_benchmarks():
    for benchmark in ["stats", "joblight", "jobrange", "jobjoin"]:
        config = CorrBoundConfig(
            benchmark_name=benchmark,
            sketch_stats_enabled=True,
            dot_product_enabled=False,
            p_max=10,
        )

        estimation_experiment(config)


def test_sketch():
    rows = [5, 10, 15, 20, 25, 50, 100]
    cols = [256, 512, 1024, 2048, 4096, 8192, 16384]
    # rows = [10]
    # cols = [16384]
    corrbound_configs: list[tuple[int, int]] = []
    for row in rows:
        for col in cols:
            corrbound_configs.append((row, col))

    # for benchmark in ["stats"]:
    for benchmark in ["joblight", "stats"]:
        for row, col in corrbound_configs:
            print(f"Running CorrBound with {row} estimates and {col} bins")
            result_dir = f"accuracy_acyclic_sketch_r{row}_c{col}"
            corrbound_config = CorrBoundConfig(
                benchmark_name=benchmark,
                sketch_stats_enabled=True,
                dot_product_enabled=False,
                num_estimates=row,
                bins=col,
                result_dir=result_dir,
            )
            time_dict = build_corrbound_statistics(corrbound_config, recompute_corrbound_statistics=True)
            # save the time_dict to a json file
            time_dir = f"{CorrBoundPaths.RESULTS_DIR}/{result_dir}/{benchmark}/"
            # mkdir
            os.makedirs(time_dir, exist_ok=True)
            with open(f"{time_dir}/corrbound_statistics_times.json", "w") as f:
                json.dump(time_dict, f)

            estimation_experiment(corrbound_config, verbose=False)


def test_exact():

    for benchmark in ["stats", "joblight"]:
        result_dir = "accuracy_acyclic_ipbound_exact"
        corrbound_config = CorrBoundConfig(
            benchmark_name=benchmark,
            sketch_stats_enabled=False,
            dot_product_enabled=True,
            dot_product_num_tables=3,
            dot_product_self_join=False,
            dot_product_pred_computation="exact",
            dot_product_pred_type="all",
            result_dir=result_dir,
        )
        estimation_experiment(corrbound_config, verbose=False)


def test_join_corr_norms():
    # for benchmark in ["stats", "joblight"]:
    for benchmark in ["stats"]:
        result_dir = "accuracy_acyclic_join_corr_norms"
        corrbound_config = CorrBoundConfig(
            benchmark_name=benchmark,
            join_corr_norms_enabled=True,
            result_dir=result_dir,
        )
        # _ = build_corrbound_statistics(corrbound_config, recompute_corrbound_statistics=True)
        estimation_experiment(corrbound_config, override_query_ids=[66], verbose=True)


def test_sketch_special_settings():
    # uci sketch
    num_tables = [3]
    bin_numbers = [100, 1000, 10000, 100000, 1_000_000, 10_000_000]
    for num_table in num_tables:
        for bin_number in bin_numbers:
            for benchmark in ["joblight", "stats"]:
                corrbound_config = CorrBoundConfig(
                    benchmark_name=benchmark,
                    sketch_stats_enabled=False,
                    dot_product_enabled=False,
                    uci_sketch_enabled=True,
                    uci_sketch_bin_number=bin_number,
                    uci_sketch_num_tables=num_table,
                    result_dir=f"corrbound_with_uci_sketch_bin_{bin_number}",
                )

                # _ = build_corrbound_statistics(corrbound_config, recompute_corrbound_statistics=True)
                estimation_experiment(corrbound_config, verbose=False)


if __name__ == "__main__":
    # read the result from input

    result_dir = sys.argv[1] if len(sys.argv) > 1 else "test_run"
    print(f"result_dir: {result_dir}")

    test_sketch_special_settings()
