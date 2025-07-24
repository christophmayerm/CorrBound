# pyright: reportMissingTypeStubs=false

import itertools
import time
from duckdb import DuckDBPyConnection
import pandas as pd
import torch

from corrbound.acyclic.dot_prod_stat_fetcher.dot_prod import compute_exact_join_size
from corrbound.acyclic.join_graph.predicate import EqualityPredicate, InequalityPredicate
from corrbound.acyclic.join_graph.vertex import Vertex
from corrbound.config.benchmark_schema import BenchmarkSchema, load_benchmark_schema
from corrbound.config.corrbound_config import CorrBoundConfig
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
from corrbound.sketches.equi_width_histogram import EquiWidthBucketHistogram
from corrbound.sketches.mcvs import MCVs
from corrbound.sketches.relation_sketch import RelationSketch
from corrbound.sketches.sketch_utils import load_sketches, load_mcvs, load_histograms

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.join_graph.join_graph_utils import get_subqueries, get_subqueries_w_n_tables

from corrbound.utils.types import DotProdStats, JoinSketchId, ThreeWayJoin


class ThreeWayJoinSketch:
    """
    Sketches for three-way joins.
    """

    def __init__(
        self,
        benchmark_schema: BenchmarkSchema,
        db_manager: DatabaseManager,  # for computing the true join size
    ):
        self.benchmark_schema: BenchmarkSchema = benchmark_schema
        self.db_manager: DatabaseManager = db_manager

        self.hash_1_sketches: dict[JoinSketchId, RelationSketch] = load_sketches(benchmark_schema, "hash_1")
        self.hash_2_sketches: dict[JoinSketchId, RelationSketch] = load_sketches(benchmark_schema, "hash_2")
        self.hash_1_2_sketches: dict[JoinSketchId, RelationSketch] = load_sketches(benchmark_schema, "hash_1_2")

        # self.mcvs: dict[str, dict[str, MCVs]] = load_mcvs(benchmark_schema)
        # self.histograms: dict[str, dict[str, EquiWidthBucketHistogram]] = load_histograms(benchmark_schema)

    def compute_three_way_join_sketch_estimate(
        self,
        join_graph: JoinGraph,
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, list[tuple[str, int, float, float, float, float]], float]:
        """
        Compute the three-way join sketch estimate for the given join graph.
        """
        three_way_join_combinations = get_subqueries_w_n_tables(join_graph, 3, False)
        results: DotProdStats = []
        sketch_errors: list[tuple[str, int, float, float, float, float]] = (
            []
        )  # (info, sketch_error, true_join_size, estimate, estimate_time_ms)
        overall_estimate_time_ms: float = 0

        con: DuckDBPyConnection = self.db_manager.create_or_load_db(read_only=True)
        for join_pool_id, alias_col_pairs in three_way_join_combinations:
            alias_1: str = alias_col_pairs[0][0]
            alias_2: str = alias_col_pairs[1][0]
            alias_3: str = alias_col_pairs[2][0]
            relation_1: str = join_graph.vertices[alias_1].relation_name
            relation_2: str = join_graph.vertices[alias_2].relation_name
            relation_3: str = join_graph.vertices[alias_3].relation_name
            join_attribute_1: str = alias_col_pairs[0][1]
            join_attribute_2: str = alias_col_pairs[1][1]
            join_attribute_3: str = alias_col_pairs[2][1]

            vertex_1: Vertex = join_graph.vertices[alias_1]
            vertex_2: Vertex = join_graph.vertices[alias_2]
            vertex_3: Vertex = join_graph.vertices[alias_3]

            # three_way_join: ThreeWayJoin = (
            #     (relation_1, join_attribute_1),
            #     equality_predicates_1,
            #     inequality_predicates_1,
            #     (relation_2, join_attribute_2),
            #     equality_predicates_2,
            #     inequality_predicates_2,
            #     (relation_3, join_attribute_3),
            #     equality_predicates_3,
            #     inequality_predicates_3,
            # )

            # timer
            start_time = time.time()
            estimate: int = self.estimate_join_size(
                con,
                relation_1,
                relation_2,
                relation_3,
                join_attribute_1,
                join_attribute_2,
                join_attribute_3,
                vertex_1,
                vertex_2,
                vertex_3,
                join_graph,
            )
            end_time = time.time()
            estimate_time_ms = (end_time - start_time) * 1000
            overall_estimate_time_ms += estimate_time_ms

            if compute_true_join_size:
                true_join_size: int = compute_exact_join_size(con, join_graph, alias_col_pairs)

                info: str = (
                    f"{relation_1}.{join_attribute_1} = {relation_2}.{join_attribute_2} = {relation_3}.{join_attribute_3} WHERE "
                    + " AND ".join([p.to_sql(alias_1) for p in equality_predicates_1])
                    + " AND "
                    + " AND ".join([p.to_sql(alias_2) for p in equality_predicates_2])
                    + " AND "
                    + " AND ".join([p.to_sql(alias_3) for p in equality_predicates_3])
                    + " AND "
                    + " AND ".join([p.to_sql(alias_1) for p in inequality_predicates_1])
                    + " AND "
                    + " AND ".join([p.to_sql(alias_2) for p in inequality_predicates_2])
                    + " AND "
                    + " AND ".join([p.to_sql(alias_3) for p in inequality_predicates_3])
                )

                sketch_errors.append(
                    (info, 3, estimate * 1.0 / true_join_size, true_join_size, estimate, estimate_time_ms)
                )

            results.append((join_pool_id, [alias_1, alias_2, alias_3], estimate))

        con.close()

        return results, sketch_errors, overall_estimate_time_ms

    def estimate_join_size(
        self,
        con: DuckDBPyConnection,
        relation_name_1: str,
        relation_name_2: str,
        relation_name_3: str,
        join_attribute_1: str,
        join_attribute_2: str,
        join_attribute_3: str,
        vertex_1: Vertex,
        vertex_2: Vertex,
        vertex_3: Vertex,
        join_graph: JoinGraph,
    ) -> int:
        """
        Estimate the join size for the given three-way join with the given predicates.
        Three cases:
            hash_1 * relation_x, hash_1_2 * relation_y, hash_2 * relation_z, where
            x != y != z in {1, 2, 3}
        """
        all_estimates: list[torch.Tensor] = []

        for hash_sketch_1, hash_sketch_2, hash_sketch_3 in [
            (self.hash_1_sketches, self.hash_1_2_sketches, self.hash_2_sketches),
            # (self.hash_1_sketches, self.hash_2_sketches, self.hash_1_2_sketches),
            (self.hash_2_sketches, self.hash_1_sketches, self.hash_1_2_sketches),
            # (self.hash_2_sketches, self.hash_1_2_sketches, self.hash_1_sketches),
            (self.hash_1_2_sketches, self.hash_1_sketches, self.hash_2_sketches),
            # (self.hash_1_2_sketches, self.hash_2_sketches, self.hash_1_sketches),
        ]:

            sketch_1: RelationSketch = hash_sketch_1[
                (relation_name_1, join_attribute_1)
            ]  # relation_1, join_attribute_1
            sketch_2: RelationSketch = hash_sketch_2[
                (relation_name_2, join_attribute_2)
            ]  # relation_2, join_attribute_2
            sketch_3: RelationSketch = hash_sketch_3[
                (relation_name_3, join_attribute_3)
            ]  # relation_3, join_attribute_3

            matrix_1: torch.Tensor = sketch_1.get_sketch_matrix_by_predicates(vertex_1)
            matrix_2: torch.Tensor = sketch_2.get_sketch_matrix_by_predicates(vertex_2)
            matrix_3: torch.Tensor = sketch_3.get_sketch_matrix_by_predicates(vertex_3)

            # multiply the sketches element-wise
            result: torch.Tensor = matrix_1 * matrix_2 * matrix_3

            # sum across bins to get estimates
            # if the result is sparse, convert it to dense
            if result.is_sparse:
                result = result.to_dense()
            estimates: torch.Tensor = torch.sum(result, dim=1)
            all_estimates.append(estimates)

        return int(torch.median(torch.cat(all_estimates)).item())  # pyright: ignore[reportUnknownMemberType]
