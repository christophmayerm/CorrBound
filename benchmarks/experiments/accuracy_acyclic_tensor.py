# pyright: reportMissingTypeStubs=false

import json
import os
from duckdb import DuckDBPyConnection
from tqdm import tqdm
import sys
from pathlib import Path
import time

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
from corrbound.tensor.k_way_approx import load_dict_vectors as load_k_way_vectors
from corrbound.tensor.two_way_approx import load_dict_vectors as load_two_way_vectors

from corrbound.tensor.data_preparation import prepare_tensor_decompositions
from corrbound.tensor.data_preparation_svd import prepare_tensor_decompositions_svd

def estimation_experiment_subqueries(config: CorrBoundConfig, verbose: bool = False, override_query_ids: list[int] | None = None, R: str = "MAX"):
    
    benchmark = config.benchmark_name

    estimation_result_path = f"{CorrBoundPaths.RESULTS_DIR}/{config.result_dir}/{benchmark}/subqueries/"

    if not os.path.exists(estimation_result_path):
        os.makedirs(estimation_result_path)

    # workload file
    workload_file = f"{CorrBoundPaths.WORKLOADS_DIR}/{benchmark}/{benchmark}_subqueries.csv"
    
    df = pd.read_csv(workload_file, sep="|")
    df["subquery_id"] = df.groupby("QueryID").cumcount() + 1

    estimates: list[float] = []
    this_query_ids: list[int] = []
    sketch_errors: list[tuple[str, int, float, float, float, float]] = []

    corrbound = CorrBound(config)
    estimation_times: list[float] = []
    for i in tqdm(range(len(df))):
        query_id = df.iloc[i]["QueryID"]
        subquery_id = df.iloc[i]["subquery_id"]
        query_id = f"{query_id}_{subquery_id}"

        this_query_ids.append(query_id)
        query_sql = df.iloc[i]["SQL"]

        # estimation - estimation, sketch_errors, dot_product_estimation_time
        this_estimate, this_sketch_errors, this_dot_product_estimation_time = corrbound.estimate(
            input_query_sql=query_sql,
            query_id=query_id,
            verbose=False,
        )
        sketch_errors.extend(this_sketch_errors)

        if override_query_ids is not None:
            print(f"query_id: {query_id}, estimate: {this_estimate}")

        estimates.append(this_estimate)
        estimation_times.append(this_dot_product_estimation_time)
        
    result = pd.DataFrame(
        {
            "QueryID": this_query_ids,
            "corrbound_Estimate": estimates,
        }
    )
    result.to_csv(
        f"{estimation_result_path}/corrbound_{benchmark}_full_estimations_R{R}_intra_inter_most_selective.csv",
        index=False,
    )
    
    # write this_dot_product_estimation_time to a json file
    with open(f"{estimation_result_path}/dot_product_estimation_time_{benchmark}_R{R}.json", "w") as f:
        json.dump({"dot_product_estimation_time": estimation_times}, f)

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

def estimation_experiment(config: CorrBoundConfig, verbose: bool = False, override_query_ids: list[int] | None = None, R: str = "MAX"):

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

    corrbound = CorrBound(config)
    estimation_times: list[float] = []
    for i in tqdm(range(len(query_ids))):
        query_id = query_ids[i]

        this_query_ids.append(query_id)
        query_sql = queries[query_id - 1]

        if override_query_ids is not None:
            print(query_sql)

        print("Query ID: ", query_id)
        print(query_sql)

        # estimation - estimation, sketch_errors, dot_product_estimation_time
        this_estimate, this_sketch_errors, this_dot_product_estimation_time = corrbound.estimate(
            input_query_sql=query_sql,
            query_id=query_id,
            verbose=False,
        )
        sketch_errors.extend(this_sketch_errors)

        if override_query_ids is not None:
            print(f"query_id: {query_id}, estimate: {this_estimate}")

        estimates.append(this_estimate)
        estimation_times.append(this_dot_product_estimation_time)
        
    result = pd.DataFrame(
        {
            "QueryID": this_query_ids,
            "corrbound_Estimate": estimates,
        }
    )
    result.to_csv(
        f"{estimation_result_path}/corrbound_{benchmark}_full_estimations_R{R}_intra_inter_most_selective.csv",
        index=False,
    )
    
    # write this_dot_product_estimation_time to a json file
    with open(f"{estimation_result_path}/dot_product_estimation_time_{benchmark}_R{R}.json", "w") as f:
        json.dump({"dot_product_estimation_time": estimation_times}, f)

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
        f"{estimation_result_path}/{estimator_name}_{benchmark}_full_estimations_R{R}.csv",
        index=False,
    )


def build_benchmarks():

    for benchmark in ["joblight"]: #["stats" , "joblight", "jobrange", "jobjoin"]:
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
    for benchmark in ["joblight"]: #["stats" , "joblight", "jobrange", "jobjoin"]:
        config = CorrBoundConfig(
            benchmark_name=benchmark,
            sketch_stats_enabled=True,
            dot_product_enabled=False,
            p_max=10,
        )

        estimation_experiment(config)


if __name__ == "__main__":
    # read the result from input
    
    # set env variable to use tensor decomposition
    os.environ["CORRBOUND_MODE"] = "tensor"

    build_benchmarks()
    
    dict_benchmarks = {
        #"joblight": ["50000", "100000", "250000", "500000", "750000", "1000000", "9000000"],
        "stats": ["5000", "10000", "15000","20000", "25000", "30000", "9000000"],
    }
    
        
    for benchmark, R_vals in dict_benchmarks.items():
        
        result_dir = sys.argv[1] if len(sys.argv) > 1 else "accuracy_acyclic"
        print(f"result_dir: {result_dir}")
        
        corrbound_config = CorrBoundConfig(
                benchmark_name=benchmark,
                sketch_stats_enabled=False,
                dot_product_enabled=False,
                tensor_enabled=True,
                result_dir=result_dir,
                join_corr_norms_enabled=True,
            )
        
        _ = build_corrbound_statistics(corrbound_config, recompute_corrbound_statistics=True)
        # set environment variable to based on the benchmark
        os.environ["BENCHMARK"] = benchmark
        
        start_time_decomp = time.time()
        prepare_tensor_decompositions(R_vals, benchmark)
        end_time_decomp = time.time()
        print(f"Time taken for tensor decomposition: {end_time_decomp - start_time_decomp} seconds")
        
        start_time_decomp_svd = time.time()
        prepare_tensor_decompositions_svd(benchmark)
        end_time_decomp_svd = time.time()
        print(f"Time taken for SVD: {end_time_decomp_svd - start_time_decomp_svd} seconds")
        
        # Load the two-way vectors once per benchmark (doesn't change with R)
        load_two_way_vectors(benchmark)
        
        for R in R_vals:
            
            # Load the appropriate k-way dict_vectors for this R value and benchmark
            load_k_way_vectors(benchmark, R)
            
            file_k_way = f"{CorrBoundPaths.OUTPUT_DIR}/tensor_objs/dict_vectors_k_way_join_{benchmark}_{R}.pkl"

            schema_data: BenchmarkSchema = load_benchmark_schema(corrbound_config)
            con: DuckDBPyConnection = DatabaseManager(schema_data).create_or_load_db(False)
            con.close()
            
            #estimation_experiment_subqueries(corrbound_config, verbose=False, R=R)#, override_query_ids=[144])
            estimation_experiment(corrbound_config, verbose=False, R=R)#, override_query_ids=[68])
            