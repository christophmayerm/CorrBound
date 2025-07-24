#!/usr/bin/env python3
"""
execute_sqls.py

1) Builds/loads a DuckDB database connection via DatabaseManager.
2) Generates the Lp-norm SQL commands from sql_generation.py for the chosen benchmark.
3) Executes them one by one, measuring time per 'tag'.
4) Prints a time breakdown.

Usage:
  python execute_sqls.py
"""

from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.acyclic.stat_generator.sql_statistics_generator import generate_all_sql_for_benchmark

# from corrbound.acyclic.stat_generator.sm_experiments import generate_sm_commands
from corrbound.config.paths import CorrBoundPaths
from corrbound.config.benchmark_schema import load_benchmark_schema
from corrbound.acyclic.stat_generator.sql_utils import SqlCommand
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager

from corrbound.utils.sql_execution import execute_with_timing, write_commands_to_file


def create_corrbound_statistics(corrbound_config: CorrBoundConfig) -> dict[str, float]:

    schema_data = load_benchmark_schema(corrbound_config)

    # 2) Build or load the DB connection
    #    The DatabaseManager references config.DATA_DIR, etc.
    db_manager = DatabaseManager(benchmark_schema=schema_data)
    con = db_manager.create_or_load_db(read_only=False)

    # 3) Generate the Lp-norm SQL commands
    commands: list[SqlCommand] = generate_all_sql_for_benchmark(con, corrbound_config)

    # 3a) write the commands to a file for inspection
    sql_file = CorrBoundPaths.GENERATED_SQL_DIR / f"{corrbound_config.benchmark_name}_lpnorm_queries.sql"
    write_commands_to_file(commands, str(sql_file))
    print(f"Done. See {CorrBoundPaths.GENERATED_SQL_DIR} for all generated SQL statements.")

    # 4) Execute with timing
    times_dict = execute_with_timing(commands, con)

    # 5) Print a breakdown
    print("=== Execution Time Breakdown by Tag ===")
    overall_time = sum(times_dict.values())
    # sort by the values
    items = [item for item in sorted(times_dict.items(), key=lambda x: x[1], reverse=True)]
    for tag, total_time in items:
        print(f"{tag}: {total_time:.3f} seconds -- {total_time * 100 / overall_time:.3f}%")
    print(f"Total time: {overall_time:.3f} seconds")

    con.close()

    return times_dict


# def generate_sqls(benchmark, p_max=10):
#     # 1) Create config. Example using benchmark='joblight'
#     config = Config(
#         benchmark_name=benchmark,
#         max_mcv=5000,
#         default_buckets=128,
#         drop_temp_tables=True,
#         p_max=p_max,  # for demonstration, up to p=3
#     )
#
#     schema_data = load_benchmark_schema(config.schema_path)
#
#     # 2) Build or load the DB connection
#     #    The DatabaseManager references config.DATA_DIR, etc.
#     db_manager = DatabaseManager(benchmark=config.benchmark_name, benchmark_schema=schema_data, lpnorm_config=config)
#     con = db_manager.create_or_load_db(read_only=False)
#
#     # 3) Generate the Lp-norm SQL commands
#     commands = generate_all_sql_for_benchmark(con, config)
#
#     # 3a) Optionally, write them to a file for inspection
#     sql_file = config.GENERATED_SQL_DIR / f"{config.benchmark_name}_lpnorm_queries.sql"
#     _write_commands_to_file(commands, str(sql_file))
#     print(f"Done. See {config.GENERATED_SQL_DIR} for all generated SQL statements.")
#     con.close()
#
#
# # time the time to generate the sqls
# def time_generate_sqls():
#     benchmarks = ["stats", "joblight", "jobrange", "jobjoin"]
#     for benchmark in benchmarks:
#         start = time.perf_counter()
#         generate_sqls(benchmark)
#         end = time.perf_counter()
#         print(f"Time to generate sqls for {benchmark}: {end - start} seconds")
#
#
# def experiments(p_max=10, include_l0=True, include_l_inf=True):
#     # benchmarks = ["stats", "joblight", "jobrange", "jobjoin", "sm"]
#     benchmarks = ["sm"]
#
#     important_tags = [
#         "BASE",
#         "RANGE",
#         "MCV",
#         "PREFIX",
#         "JOIN_FKPK",
#         "FKPK_MCV",
#         "FKPK_RANGE",
#         "CREATE_MCV_TABLE",
#         "CREATE_HISTOGRAM_TABLE",
#     ]
#     result = {}
#     result["benchmark"] = []
#     result["total_time"] = []
#     for tag in important_tags:
#         result[tag] = []
#
#     # run the experiments and get the times
#     for benchmark in benchmarks:
#         times_dict = main(benchmark, p_max, include_l0, include_l_inf)
#         result["benchmark"].append(benchmark)
#         result["total_time"].append(sum(times_dict.values()))
#         for tag in important_tags:
#             result[tag].append(times_dict.get(tag, 0))
#
#     # write the times to a csv file
#     df = pd.DataFrame(result)
#     return df
#     # df.to_csv("times.csv", index=False)
#
#
# def get_experiment_result():
#     df1 = experiments(p_max=1, include_l0=False, include_l_inf=False)
#     df1["mode"] = "p1"
#
#     df2 = experiments(p_max=10, include_l0=True, include_l_inf=True)
#     df2["mode"] = "lp-norms"
#
#     # concatenate df1 and df2
#     df = pd.concat([df1, df2])
#
#     # sum the columns "JOIN_FKPK", "FKPK_MCV", "FKPK_RANGE"
#     df["PKFK"] = df["JOIN_FKPK"] + df["FKPK_MCV"] + df["FKPK_RANGE"]
#     # merge the columns "CREATE_MCV_TABLE" and "MCV"
#     df["MCV"] = df["CREATE_MCV_TABLE"] + df["MCV"]
#     # merge the columns "CREATE_HISTOGRAM_TABLE" and "RANGE"
#     df["RANGE"] = df["CREATE_HISTOGRAM_TABLE"] + df["RANGE"]
#     # reorder the columns
#     df = df[["benchmark", "mode", "total_time", "BASE", "MCV", "RANGE", "PKFK", "PREFIX"]]
#     # sort by benchmark
#     df = df.sort_values(by="benchmark")
#
#     df.to_csv("times.csv", index=False)

#
# if __name__ == "__main__":
#     # get_experiment_result()
#
#     # time_generate_sqls()
#     main("joblight", p_max=10, include_l0=True, include_l_inf=True)
#     main("stats", p_max=10, include_l0=True, include_l_inf=True)
#     main("jobrange", p_max=10, include_l0=True, include_l_inf=True)
#     main("jobjoin", p_max=10, include_l0=True, include_l_inf=True)
#
#     # main("sm", p_max=30)
#     # main("sm", p_max=1, include_l0=False, include_l_inf=False)
