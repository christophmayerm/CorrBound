from collections import defaultdict
import json
import sys
import time
from duckdb import DuckDBPyConnection
from corrbound.config.benchmark_schema import BenchmarkSchema, load_benchmark_schema
from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
from corrbound.sketches.equi_width_histogram import EquiWidthBucketHistogram
from corrbound.sketches.heavy_hitters import get_heavy_hitters
from corrbound.sketches.mcvs import MCVs
from corrbound.sketches.hash_functions import BinHash, SignHash
from corrbound.sketches.relation_sketch import RelationSketch
from corrbound.sketches.sketch_utils import save_sketch_memory_usage, save_sketches, save_mcvs, save_histograms
from corrbound.utils.sql_execution import select_timestamp
from corrbound.utils.types import JoinSketchId


def generate_sketch_stats(corrbound_config: CorrBoundConfig) -> dict[str, float]:
    """
    Generate sketch stats for the given benchmark schema and database manager.
    """
    benchmark_schema: BenchmarkSchema = load_benchmark_schema(corrbound_config)
    db_manager = DatabaseManager(benchmark_schema)

    times_dict: dict[str, float] = {}

    # # 1. get the MCVs and histograms for each relation
    # start_time = time.time()
    # # get the MCVs and histograms for each relation
    # mcvs: dict[str, dict[str, MCVs]] = {}
    # histograms: dict[str, dict[str, EquiWidthBucketHistogram]] = {}
    # _create_mcvs_and_histograms(benchmark_schema, db_manager, corrbound_config, mcvs, histograms)
    # end_time = time.time()
    # times_dict["sketch_mcvs_and_histograms_generation"] = end_time - start_time

    # # 1.1. get the global heavy hitter values
    # # a value is heavy if it is in the top k in at least half of the relations
    # start_time = time.time()
    # heavy_hitters: list[set[int]] = get_heavy_hitters(
    #     benchmark_schema, db_manager, corrbound_config.sketch_num_heavy_hitters
    # )
    # end_time = time.time()
    # times_dict["sketch_heavy_hitters_generation"] = end_time - start_time

    # 2. create single hash sketches for the two-way joins
    start_time = time.time()
    sign_hash_1: SignHash = SignHash(size=corrbound_config.num_estimates, k=4)
    sign_hash_2: SignHash = SignHash(size=corrbound_config.num_estimates, k=4)
    bin_hash: BinHash = BinHash(size=corrbound_config.num_estimates, bins=corrbound_config.bins, k=2)

    hash_1_sketches: dict[JoinSketchId, RelationSketch] = _create_hash_sketches(
        benchmark_schema, db_manager, corrbound_config, [sign_hash_1], bin_hash
    )
    hash_2_sketches: dict[JoinSketchId, RelationSketch] = _create_hash_sketches(
        benchmark_schema, db_manager, corrbound_config, [sign_hash_2], bin_hash
    )
    hash_1_2_sketches: dict[JoinSketchId, RelationSketch] = _create_hash_sketches(
        benchmark_schema,
        db_manager,
        corrbound_config,
        [sign_hash_1, sign_hash_2],
        bin_hash,
    )
    end_time = time.time()
    times_dict["sketch_hash_sketches_generation"] = end_time - start_time

    # 3. save the sketches to disk
    # save_mcvs(benchmark_schema, mcvs)
    # save_histograms(benchmark_schema, histograms)
    save_sketches(benchmark_schema, hash_1_sketches, "hash_1")
    save_sketches(benchmark_schema, hash_2_sketches, "hash_2")
    save_sketches(benchmark_schema, hash_1_2_sketches, "hash_1_2")

    # # 4. save the memory usage to disk
    # save_sketch_memory_usage(
    #     benchmark_schema,
    #     list(hash_1_sketches.values()) + list(hash_2_sketches.values()) + list(hash_1_2_sketches.values()),
    # )
    # print("Memory usage saved to disk")

    return times_dict


def _create_hash_sketches(
    benchmark_schema: BenchmarkSchema,
    db_manager: DatabaseManager,
    corrbound_config: CorrBoundConfig,
    sign_hashes: list[SignHash],
    bin_hash: BinHash,
) -> dict[JoinSketchId, RelationSketch]:
    """
    Create sketches for all two-way joins for the given benchmark.
    The created sketches are stored on disk.

    heavy_hitters: one for each join pool
    """
    # get the join pools from the benchmark schema
    join_pools: list[list[dict[str, str]]] = benchmark_schema["join_pools"]

    # for each relation, create a sketch
    hash_sketches: dict[JoinSketchId, RelationSketch] = {}
    for i, pool in enumerate(join_pools):
        # relations in the pool join on the same attribute
        # thus we need to use the same hash function for all relations in the pool

        for relation in pool:
            relation_name: str = relation["relation"]
            join_attribute: str = relation["join_variable"]

            hash_sketches[(relation_name, join_attribute)] = RelationSketch(
                db_manager,
                relation_name,
                join_attribute,
                benchmark_schema,
                sign_hashes=sign_hashes,
                bin_hash=bin_hash,
                num_estimates=corrbound_config.num_estimates,
                bins=corrbound_config.bins,
                sketch_num_mcvs=corrbound_config.sketch_num_mcvs,
            )
    return hash_sketches


# NOTE: this is not used anymore
def _create_mcvs_and_histograms(
    benchmark_schema: BenchmarkSchema,
    db_manager: DatabaseManager,
    corrbound_config: CorrBoundConfig,
    mcvs: dict[str, dict[str, MCVs]],
    histograms: dict[str, dict[str, EquiWidthBucketHistogram]],
) -> None:
    """
    Create MCVs for each relation in the benchmark schema.
    """

    con: DuckDBPyConnection = db_manager.create_or_load_db(read_only=True)
    for relation_name, attributes in benchmark_schema["equality_predicate_variables"].items():
        if relation_name not in mcvs:
            mcvs[relation_name] = {}
        if relation_name not in histograms:
            histograms[relation_name] = {}

        for attribute in attributes:
            value_type = benchmark_schema["relations"][relation_name][attribute]
            sql = f"""
            SELECT {select_timestamp(attribute, value_type)} AS {attribute}
            FROM {relation_name}
            GROUP BY {attribute}
            HAVING {attribute} IS NOT NULL
            ORDER BY COUNT(*) DESC
            LIMIT {corrbound_config.sketch_num_mcvs}
            """
            values = con.execute(sql).fetchnumpy()[attribute]
            mcvs[relation_name][attribute] = MCVs(values, value_type)

            # create a histogram for the attribute
            sql = f"""
            SELECT DISTINCT {select_timestamp(attribute, value_type)} AS {attribute} FROM {relation_name} WHERE {attribute} IS NOT NULL
            """
            values = con.execute(sql).fetchnumpy()[attribute]
            histogram = EquiWidthBucketHistogram(values, corrbound_config.sketch_num_buckets, value_type)
            histograms[relation_name][attribute] = histogram

    for relation_name, attributes in benchmark_schema["range_predicate_variables"].items():
        if relation_name not in mcvs:
            mcvs[relation_name] = {}
        if relation_name not in histograms:
            histograms[relation_name] = {}

        for attribute in attributes:
            value_type = benchmark_schema["relations"][relation_name][attribute]
            sql = f"""
            SELECT DISTINCT {select_timestamp(attribute, value_type)} AS {attribute} FROM {relation_name} WHERE {attribute} IS NOT NULL
            """
            values = con.execute(sql).fetchnumpy()[attribute]
            histogram = EquiWidthBucketHistogram(values, corrbound_config.sketch_num_buckets, value_type)
            histograms[relation_name][attribute] = histogram

    con.close()
