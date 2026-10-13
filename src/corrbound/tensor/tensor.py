# pyright: reportMissingTypeStubs=false


import os
import time
from duckdb import DuckDBPyConnection
from corrbound.acyclic.dot_prod_stat_fetcher.dot_prod import compute_exact_join_size
from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.join_graph.join_graph_utils import get_subqueries_w_n_tables
from corrbound.acyclic.join_graph.predicate import EqualityPredicate, InequalityPredicate
from corrbound.config.benchmark_schema import BenchmarkSchema
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
from corrbound.tensor.two_way_approx import estimate_2_way_inner_product, estimate_2_way_inner_product_cached
from corrbound.tensor.k_way_approx import estimate_3_way_inner_product
from corrbound.tensor.k_way_approx import estimate_4_way_inner_product
from corrbound.tensor.k_way_approx import estimate_5_way_inner_product

from corrbound.utils.types import AliasColPair, DotProdStats

# Which predicate-conditioned degree vectors enter a generalized inner product (GIP).
#   "all"            : every predicate of the relation (equality and range) and the unconstrained
#                      vector are candidates for each join column; the GIP is the MIN over all
#                      candidate combinations (each combination is an upper bound).
#   "most_selective" : only the most selective predicate per join column (smallest l1 norm in the
#                      norms table, MCV/RANGE rows only); one combination per GIP.
# Select with CompressedTensor(..., variant=...) or the environment variable CORRBOUND_TENSOR_VARIANT.
TENSOR_VARIANTS = ("all", "most_selective")
DEFAULT_TENSOR_VARIANT = "all"


def get_tensor_variant(variant: str | None = None) -> str:
    v = variant or os.environ.get("CORRBOUND_TENSOR_VARIANT") or DEFAULT_TENSOR_VARIANT
    if v not in TENSOR_VARIANTS:
        raise ValueError(f"unknown tensor variant {v!r}; expected one of {TENSOR_VARIANTS}")
    return v


class CompressedTensor:
    """
    Compressed tensor for two way and three way joins.
    """

    def __init__(
        self,
        benchmark_schema: BenchmarkSchema,
        db_manager: DatabaseManager,
        variant: str | None = None,
    ):
        self.benchmark_schema: BenchmarkSchema = benchmark_schema
        self.db_manager: DatabaseManager = db_manager
        self.variant: str = get_tensor_variant(variant)

    def fetch_tensor_estimates(
        self,
        join_graph: JoinGraph,
        debug_timing: bool = True,
    ) -> tuple[DotProdStats, list[tuple[str, int, float, float, float, float]], float]:
        """
        Fetch the tensor estimates for the given join graph.
        OPTIMIZED: Compute 5,4,3-way joins in that order to maximize cache benefits.
        Use separate caching for 2-way joins.
        """
        # Create fresh cache for this query (ensures experimental isolation)
        from corrbound.tensor.k_way_approx import QueryMatrixCache
        from corrbound.tensor.two_way_approx import TwoWayQueryMatrixCache

        total_start_time = time.time()

        # Initialize caches
        cache_init_start = time.time()
        query_cache = QueryMatrixCache()
        two_way_cache = TwoWayQueryMatrixCache()
        cache_init_time = time.time() - cache_init_start

        # Get combinations
        combinations_start = time.time()
        two_way_join_combinations = get_subqueries_w_n_tables(join_graph, 2, False)
        three_way_join_combinations = get_subqueries_w_n_tables(join_graph, 3, False)
        four_way_join_combinations = get_subqueries_w_n_tables(join_graph, 4, False)
        five_way_join_combinations = get_subqueries_w_n_tables(join_graph, 5, False)
        combinations_time = time.time() - combinations_start

        # Compute in optimal order: 5→4→3→2 for maximum cache benefit
        # 5-way joins build up the cache with all matrix slices
        five_way_start = time.time()
        five_way_join_estimates, estimate_time_five_way = self.compute_five_way_join_estimate_cached(
            join_graph, five_way_join_combinations, query_cache, compute_true_join_size=False
        )
        five_way_total_time = time.time() - five_way_start

        # 4-way joins benefit from 5-way cache + add more entries
        four_way_start = time.time()
        four_way_join_estimates, estimate_time_four_way = self.compute_four_way_join_estimate_cached(
            join_graph, four_way_join_combinations, query_cache, compute_true_join_size=False
        )
        four_way_total_time = time.time() - four_way_start

        # 3-way joins get maximum cache hits from 5-way and 4-way
        three_way_start = time.time()
        three_way_join_estimates, estimate_time_three_way = self.compute_three_way_join_estimate_cached(
            join_graph, three_way_join_combinations, query_cache, compute_true_join_size=False
        )
        three_way_total_time = time.time() - three_way_start

        # 2-way joins now use their own cache for internal optimization
        two_way_start = time.time()
        two_way_join_estimates, estimate_time_two_way = self.compute_two_way_join_estimate_cached(
            join_graph, two_way_join_combinations, two_way_cache, compute_true_join_size=False
        )
        two_way_total_time = time.time() - two_way_start

        # Merge results
        merge_start = time.time()
        dot_product_estimation_time = (
            estimate_time_two_way + estimate_time_three_way + estimate_time_four_way + estimate_time_five_way
        )
        estimates: DotProdStats = (
            two_way_join_estimates + three_way_join_estimates + four_way_join_estimates + five_way_join_estimates
        )
        errors: list[tuple[str, int, float, float, float, float]] = []
        merge_time = time.time() - merge_start

        total_time = time.time() - total_start_time

        # Print detailed timing breakdown
        if debug_timing:
            print(f"\n=== TENSOR COMPUTATION TIMING BREAKDOWN ===")
            print(f"Cache initialization: {cache_init_time*1000:.2f}ms")
            print(f"Getting combinations: {combinations_time*1000:.2f}ms")
            print(f"")
            print(
                f"5-way joins: {five_way_total_time*1000:.2f}ms (inner: {estimate_time_five_way*1000:.2f}ms) [{len(five_way_join_combinations)} combinations]"
            )
            print(
                f"4-way joins: {four_way_total_time*1000:.2f}ms (inner: {estimate_time_four_way*1000:.2f}ms) [{len(four_way_join_combinations)} combinations]"
            )
            print(
                f"3-way joins: {three_way_total_time*1000:.2f}ms (inner: {estimate_time_three_way*1000:.2f}ms) [{len(three_way_join_combinations)} combinations]"
            )
            print(
                f"2-way joins: {two_way_total_time*1000:.2f}ms (inner: {estimate_time_two_way*1000:.2f}ms) [{len(two_way_join_combinations)} combinations]"
            )
            print(f"")
            print(f"Result merging: {merge_time*1000:.2f}ms")
            print(f"Total time: {total_time*1000:.2f}ms")
            print(f"Inner computation time: {dot_product_estimation_time*1000:.2f}ms")
            print(f"")
            print(f"Cache statistics:")
            print(f"  K-way cache: {query_cache.get_cache_stats()}")
            print(f"  2-way cache: {two_way_cache.get_cache_stats()}")
            print(f"==========================================")

        # Both caches go out of scope here - no caching across queries!
        return estimates, errors, dot_product_estimation_time

    def compute_two_way_join_estimate(
        self,
        join_graph: JoinGraph,
        two_way_join_combinations: list[tuple[int, list[AliasColPair]]],
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, list[tuple[str, int, float, float, float, float]]]:
        """
        Compute the two-way join sketch estimate for the given join graph.
        """
        results: DotProdStats = []
        sketch_errors: list[tuple[str, int, float, float, float, float]] = (
            []
        )  # (info, sketch_error, true_join_size, estimate, estimate_time_ms)

        for join_pool_id, alias_col_pairs in two_way_join_combinations:
            alias_1: str = alias_col_pairs[0][0]
            alias_2: str = alias_col_pairs[1][0]
            relation_1: str = join_graph.vertices[alias_1].relation_name
            relation_2: str = join_graph.vertices[alias_2].relation_name
            join_attribute_1: str = alias_col_pairs[0][1]
            join_attribute_2: str = alias_col_pairs[1][1]

            equality_predicates_1: list[EqualityPredicate] = join_graph.vertices[alias_1].equalities
            # inequality_predicates_1: list[InequalityPredicate] = join_graph.vertices[alias_1].inequalities
            equality_predicates_2: list[EqualityPredicate] = join_graph.vertices[alias_2].equalities
            # inequality_predicates_2: list[InequalityPredicate] = join_graph.vertices[alias_2].inequalities

            estimate_time: float = 0.0

            estimates: list[int] = [0]
            predicates_1 = [None]
            if join_attribute_1 not in join_graph.vertices[alias_1].most_selective_predicates:
                predicates_1 = [None]
            elif len(join_graph.vertices[alias_1].most_selective_predicates[join_attribute_1]) > 0:
                predicates_1 = [join_graph.vertices[alias_1].most_selective_predicates[join_attribute_1][0]]

            predicates_2 = [None]
            if join_attribute_2 not in join_graph.vertices[alias_2].most_selective_predicates:
                predicates_2 = [None]
            elif len(join_graph.vertices[alias_2].most_selective_predicates[join_attribute_2]) > 0:
                predicates_2 = [join_graph.vertices[alias_2].most_selective_predicates[join_attribute_2][0]]

            for pred_i_1, predicate_1 in enumerate(predicates_1):
                for pred_i_2, predicate_2 in enumerate(predicates_2):

                    if predicate_1 is None:
                        data_var_1 = None
                        bucket_mcv_id_1 = None
                        is_mcv_1 = True
                    else:
                        # check whether the predicate is a equality predicate or inequality predicate
                        if isinstance(predicate_1, EqualityPredicate):
                            is_mcv_1 = True
                            bucket_mcv_id_1 = predicate_1.mcv_id
                        else:  # InequalityPredicate
                            is_mcv_1 = False
                            bucket_mcv_id_1 = predicate_1.range_id
                        data_var_1 = predicate_1.col_id

                    if predicate_2 is None:
                        data_var_2 = None
                        bucket_mcv_id_2 = None
                        is_mcv_2 = True
                    else:
                        if isinstance(predicate_2, EqualityPredicate):
                            is_mcv_2 = True
                            bucket_mcv_id_2 = predicate_2.mcv_id
                        else:  # InequalityPredicate

                            is_mcv_2 = False
                            bucket_mcv_id_2 = predicate_2.range_id
                        data_var_2 = predicate_2.col_id

                    data_var_1 = data_var_1.lower() if data_var_1 is not None else None
                    data_var_2 = data_var_2.lower() if data_var_2 is not None else None
                    estimate, runtime, _, _ = estimate_2_way_inner_product(
                        relation_1.lower(),
                        relation_2.lower(),
                        join_attribute_1.lower(),
                        join_attribute_2.lower(),
                        bucket_mcv_id_1,
                        bucket_mcv_id_2,
                        data_var_1,
                        data_var_2,
                        is_mcv_1,
                        is_mcv_2,
                    )
                    estimate_time += runtime

            # if compute_true_join_size:
            #     con: DuckDBPyConnection = self.db_manager.create_or_load_db(read_only=True)
            #     true_join_size: int = compute_exact_join_size(con, join_graph, alias_col_pairs)
            #     con.close()

            #     info: str = (
            #         f"{relation_1}.{join_attribute_1} = {relation_2}.{join_attribute_2} WHERE "
            #         + " AND ".join([p.to_sql(alias_1) for p in equality_predicates_1])
            #         + " AND "
            #         + " AND ".join([p.to_sql(alias_2) for p in equality_predicates_2])
            #         + " AND "
            #         + " AND ".join([p.to_sql(alias_1) for p in inequality_predicates_1])
            #         + " AND "
            #         + " AND ".join([p.to_sql(alias_2) for p in inequality_predicates_2])
            #     )

            #     sketch_errors.append(
            #         (info, 2, estimate * 1.0 / true_join_size, true_join_size, estimate, estimate_time_ms)
            #     )

            results.append((join_pool_id, [alias_1, alias_2], estimate))

        return results, estimate_time

    def compute_three_way_join_estimate(
        self,
        join_graph: JoinGraph,
        three_way_join_combinations: list[tuple[int, list[AliasColPair]]],
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, list[tuple[str, int, float, float, float, float]]]:
        """
        Compute the three-way join sketch estimate for the given join graph.
        """
        results: DotProdStats = []
        sketch_errors: list[tuple[str, int, float, float, float, float]] = (
            []
        )  # (info, sketch_error, true_join_size, estimate, estimate_time_ms)
        estimate_time: float = 0.0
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

            equality_predicates_1: list[EqualityPredicate] = join_graph.vertices[alias_1].equalities
            # inequality_predicates_1: list[InequalityPredicate] = join_graph.vertices[alias_1].inequalities
            equality_predicates_2: list[EqualityPredicate] = join_graph.vertices[alias_2].equalities
            # inequality_predicates_2: list[InequalityPredicate] = join_graph.vertices[alias_2].inequalities
            equality_predicates_3: list[EqualityPredicate] = join_graph.vertices[alias_3].equalities
            # inequality_predicates_3: list[InequalityPredicate] = join_graph.vertices[alias_3].inequalities


            estimates: list[int] = []
            predicates_1 = [None]
            if join_attribute_1 not in join_graph.vertices[alias_1].most_selective_predicates:
                predicates_1 = [None]
            elif len(join_graph.vertices[alias_1].most_selective_predicates[join_attribute_1]) > 0:
                predicates_1 = [join_graph.vertices[alias_1].most_selective_predicates[join_attribute_1][0]]

            predicates_2 = [None]
            if join_attribute_2 not in join_graph.vertices[alias_2].most_selective_predicates:
                predicates_2 = [None]
            elif len(join_graph.vertices[alias_2].most_selective_predicates[join_attribute_2]) > 0:
                predicates_2 = [join_graph.vertices[alias_2].most_selective_predicates[join_attribute_2][0]]

            predicates_3 = [None]
            if join_attribute_3 not in join_graph.vertices[alias_3].most_selective_predicates:
                predicates_3 = [None]
            elif len(join_graph.vertices[alias_3].most_selective_predicates[join_attribute_3]) > 0:
                predicates_3 = [join_graph.vertices[alias_3].most_selective_predicates[join_attribute_3][0]]

            for pred_i_1, predicate_1 in enumerate(predicates_1):
                for pred_i_2, predicate_2 in enumerate(predicates_2):
                    for pred_i_3, predicate_3 in enumerate(predicates_3):

                        if predicate_1 is None:
                            data_var_1 = None
                            bucket_mcv_id_1 = None
                            is_mcv_1 = True
                        else:
                            # check whether the predicate is a equality predicate or inequality predicate
                            if isinstance(predicate_1, EqualityPredicate):
                                is_mcv_1 = True
                                bucket_mcv_id_1: int | None = predicate_1.mcv_id
                            else:  # InequalityPredicate
                                is_mcv_1 = False
                                bucket_mcv_id_1: int | None = predicate_1.range_id
                            data_var_1: str = predicate_1.col_id

                        if predicate_2 is None:
                            data_var_2 = None
                            bucket_mcv_id_2 = None
                            is_mcv_2 = True
                        else:
                            if isinstance(predicate_2, EqualityPredicate):
                                is_mcv_2 = True
                                bucket_mcv_id_2: int | None = predicate_2.mcv_id
                            else:  # InequalityPredicate
                                is_mcv_2 = False
                                bucket_mcv_id_2: int | None = predicate_2.range_id
                            data_var_2: str = predicate_2.col_id

                        if predicate_3 is None:
                            data_var_3 = None
                            bucket_mcv_id_3 = None
                            is_mcv_3 = True
                        else:
                            if isinstance(predicate_3, EqualityPredicate):
                                is_mcv_3 = True
                                bucket_mcv_id_3: int | None = predicate_3.mcv_id
                            else:  # InequalityPredicate
                                is_mcv_3 = False
                                bucket_mcv_id_3: int | None = predicate_3.range_id
                            data_var_3: str = predicate_3.col_id

                        data_var_1 = data_var_1.lower() if data_var_1 is not None else None
                        data_var_2 = data_var_2.lower() if data_var_2 is not None else None
                        data_var_3 = data_var_3.lower() if data_var_3 is not None else None

                        estimate, runtime, _, _, _ = estimate_3_way_inner_product(
                            relation_1.lower(),
                            relation_2.lower(),
                            relation_3.lower(),
                            join_attribute_1.lower(),
                            join_attribute_2.lower(),
                            join_attribute_3.lower(),
                            bucket_mcv_id_1,
                            bucket_mcv_id_2,
                            bucket_mcv_id_3,
                            data_var_1,
                            data_var_2,
                            data_var_3,
                            is_mcv_1,
                            is_mcv_2,
                            is_mcv_3,
                        )
                        estimate_time += runtime

                        estimates.append(estimate)

            estimate = min(estimates)  # take the min of the estimates

            if compute_true_join_size:
                con: DuckDBPyConnection = self.db_manager.create_or_load_db(read_only=True)
                true_join_size: int = compute_exact_join_size(con, join_graph, alias_col_pairs)
                con.close()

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

        return results, estimate_time

    def compute_four_way_join_estimate(
        self,
        join_graph: JoinGraph,
        three_way_join_combinations: list[tuple[int, list[AliasColPair]]],
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, list[tuple[str, int, float, float, float, float]]]:
        """
        Compute the four-way join sketch estimate for the given join graph.
        """
        results: DotProdStats = []
        sketch_errors: list[tuple[str, int, float, float, float, float]] = (
            []
        )  # (info, sketch_error, true_join_size, estimate, estimate_time_ms)
        estimate_time: float = 0.0
        for join_pool_id, alias_col_pairs in three_way_join_combinations:
            alias_1: str = alias_col_pairs[0][0]
            alias_2: str = alias_col_pairs[1][0]
            alias_3: str = alias_col_pairs[2][0]
            alias_4: str = alias_col_pairs[3][0]

            relation_1: str = join_graph.vertices[alias_1].relation_name
            relation_2: str = join_graph.vertices[alias_2].relation_name
            relation_3: str = join_graph.vertices[alias_3].relation_name
            relation_4: str = join_graph.vertices[alias_4].relation_name

            join_attribute_1: str = alias_col_pairs[0][1]
            join_attribute_2: str = alias_col_pairs[1][1]
            join_attribute_3: str = alias_col_pairs[2][1]
            join_attribute_4: str = alias_col_pairs[3][1]

            equality_predicates_1: list[EqualityPredicate] = join_graph.vertices[alias_1].equalities
            inequality_predicates_1: list[InequalityPredicate] = join_graph.vertices[alias_1].inequalities
            equality_predicates_2: list[EqualityPredicate] = join_graph.vertices[alias_2].equalities
            inequality_predicates_2: list[InequalityPredicate] = join_graph.vertices[alias_2].inequalities
            equality_predicates_3: list[EqualityPredicate] = join_graph.vertices[alias_3].equalities
            inequality_predicates_3: list[InequalityPredicate] = join_graph.vertices[alias_3].inequalities
            equality_predicates_4: list[EqualityPredicate] = join_graph.vertices[alias_4].equalities
            inequality_predicates_4: list[InequalityPredicate] = join_graph.vertices[alias_4].inequalities

            predicates_1 = [None]
            if join_attribute_1 not in join_graph.vertices[alias_1].most_selective_predicates:
                predicates_1 = [None]
            elif len(join_graph.vertices[alias_1].most_selective_predicates[join_attribute_1]) > 0:
                predicates_1 = [join_graph.vertices[alias_1].most_selective_predicates[join_attribute_1][0]]

            predicates_2 = [None]
            if join_attribute_2 not in join_graph.vertices[alias_2].most_selective_predicates:
                predicates_2 = [None]
            elif len(join_graph.vertices[alias_2].most_selective_predicates[join_attribute_2]) > 0:
                predicates_2 = [join_graph.vertices[alias_2].most_selective_predicates[join_attribute_2][0]]

            predicates_3 = [None]
            if join_attribute_3 not in join_graph.vertices[alias_3].most_selective_predicates:
                predicates_3 = [None]
            elif len(join_graph.vertices[alias_3].most_selective_predicates[join_attribute_3]) > 0:
                predicates_3 = [join_graph.vertices[alias_3].most_selective_predicates[join_attribute_3][0]]

            predicates_4 = [None]
            if join_attribute_4 not in join_graph.vertices[alias_4].most_selective_predicates:
                predicates_4 = [None]
            elif len(join_graph.vertices[alias_4].most_selective_predicates[join_attribute_4]) > 0:
                predicates_4 = [join_graph.vertices[alias_4].most_selective_predicates[join_attribute_4][0]]

            estimates: list[int] = []
            for pred_i_1, predicate_1 in enumerate(predicates_1):
                for pred_i_2, predicate_2 in enumerate(predicates_2):
                    for pred_i_3, predicate_3 in enumerate(predicates_3):
                        for pred_i_4, predicate_4 in enumerate(predicates_4):

                            if predicate_1 is None:
                                data_var_1 = None
                                bucket_mcv_id_1 = None
                                is_mcv_1 = True
                            else:
                                if isinstance(predicate_1, EqualityPredicate):
                                    is_mcv_1 = True
                                    bucket_mcv_id_1: int | None = predicate_1.mcv_id
                                else:  # InequalityPredicate
                                    is_mcv_1 = False
                                    bucket_mcv_id_1: int | None = predicate_1.range_id
                                data_var_1: str = predicate_1.col_id

                            if predicate_2 is None:
                                data_var_2 = None
                                bucket_mcv_id_2 = None
                                is_mcv_2 = True
                            else:
                                if isinstance(predicate_2, EqualityPredicate):
                                    is_mcv_2 = True
                                    bucket_mcv_id_2: int | None = predicate_2.mcv_id
                                else:  # InequalityPredicate
                                    is_mcv_2 = False
                                    bucket_mcv_id_2: int | None = predicate_2.range_id
                                data_var_2: str = predicate_2.col_id

                            if predicate_3 is None:
                                data_var_3 = None
                                bucket_mcv_id_3 = None
                                is_mcv_3 = True
                            else:
                                if isinstance(predicate_3, EqualityPredicate):
                                    is_mcv_3 = True
                                    bucket_mcv_id_3: int | None = predicate_3.mcv_id
                                else:  # InequalityPredicate
                                    is_mcv_3 = False
                                    bucket_mcv_id_3: int | None = predicate_3.range_id
                                data_var_3: str = predicate_3.col_id

                            if predicate_4 is None:
                                data_var_4 = None
                                bucket_mcv_id_4 = None
                                is_mcv_4 = True
                            else:
                                if isinstance(predicate_4, EqualityPredicate):
                                    is_mcv_4 = True
                                    bucket_mcv_id_4: int | None = predicate_4.mcv_id
                                else:  # InequalityPredicate
                                    is_mcv_4 = False
                                    bucket_mcv_id_4: int | None = predicate_4.range_id
                                data_var_4: str = predicate_4.col_id

                            data_var_1 = data_var_1.lower() if data_var_1 is not None else None
                            data_var_2 = data_var_2.lower() if data_var_2 is not None else None
                            data_var_3 = data_var_3.lower() if data_var_3 is not None else None
                            data_var_4 = data_var_4.lower() if data_var_4 is not None else None

                            estimate, runtime, _, _, _, _ = estimate_4_way_inner_product(
                                relation_1.lower(),
                                relation_2.lower(),
                                relation_3.lower(),
                                relation_4.lower(),
                                join_attribute_1.lower(),
                                join_attribute_2.lower(),
                                join_attribute_3.lower(),
                                join_attribute_4.lower(),
                                bucket_mcv_id_1,
                                bucket_mcv_id_2,
                                bucket_mcv_id_3,
                                bucket_mcv_id_4,
                                data_var_1,
                                data_var_2,
                                data_var_3,
                                data_var_4,
                                is_mcv_1,
                                is_mcv_2,
                                is_mcv_3,
                                is_mcv_4,
                            )
                            estimate_time += runtime
                            estimates.append(estimate)

                estimate = min(estimates)  # take the min of the estimates

            results.append((join_pool_id, [alias_1, alias_2, alias_3, alias_4], estimate))

        return results, estimate_time

    def compute_five_way_join_estimate(
        self,
        join_graph: JoinGraph,
        five_way_join_combinations: list[tuple[int, list[AliasColPair]]],
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, list[tuple[str, int, float, float, float, float]]]:
        """
        Compute the five-way join sketch estimate for the given join graph.
        """
        results: DotProdStats = []
        estimate_time: float = 0.0
        for join_pool_id, alias_col_pairs in five_way_join_combinations:
            alias_1: str = alias_col_pairs[0][0]
            alias_2: str = alias_col_pairs[1][0]
            alias_3: str = alias_col_pairs[2][0]
            alias_4: str = alias_col_pairs[3][0]
            alias_5: str = alias_col_pairs[4][0]

            relation_1: str = join_graph.vertices[alias_1].relation_name
            relation_2: str = join_graph.vertices[alias_2].relation_name
            relation_3: str = join_graph.vertices[alias_3].relation_name
            relation_4: str = join_graph.vertices[alias_4].relation_name
            relation_5: str = join_graph.vertices[alias_5].relation_name

            join_attribute_1: str = alias_col_pairs[0][1]
            join_attribute_2: str = alias_col_pairs[1][1]
            join_attribute_3: str = alias_col_pairs[2][1]
            join_attribute_4: str = alias_col_pairs[3][1]
            join_attribute_5: str = alias_col_pairs[4][1]

            equality_predicates_1: list[EqualityPredicate] = join_graph.vertices[alias_1].equalities
            # inequality_predicates_1: list[InequalityPredicate] = join_graph.vertices[alias_1].inequalities
            equality_predicates_2: list[EqualityPredicate] = join_graph.vertices[alias_2].equalities
            # inequality_predicates_2: list[InequalityPredicate] = join_graph.vertices[alias_2].inequalities
            equality_predicates_3: list[EqualityPredicate] = join_graph.vertices[alias_3].equalities
            # inequality_predicates_3: list[InequalityPredicate] = join_graph.vertices[alias_3].inequalities
            equality_predicates_4: list[EqualityPredicate] = join_graph.vertices[alias_4].equalities
            # inequality_predicates_4: list[InequalityPredicate] = join_graph.vertices[alias_4].inequalities
            equality_predicates_5: list[EqualityPredicate] = join_graph.vertices[alias_5].equalities
            # inequality_predicates_5: list[InequalityPredicate] = join_graph.vertices[alias_5].inequalities

            predicates_1 = [None]
            if join_attribute_1 not in join_graph.vertices[alias_1].most_selective_predicates:
                predicates_1 = [None]
            elif len(join_graph.vertices[alias_1].most_selective_predicates[join_attribute_1]) > 0:
                predicates_1 = [join_graph.vertices[alias_1].most_selective_predicates[join_attribute_1][0]]

            predicates_2 = [None]
            if join_attribute_2 not in join_graph.vertices[alias_2].most_selective_predicates:
                predicates_2 = [None]
            elif len(join_graph.vertices[alias_2].most_selective_predicates[join_attribute_2]) > 0:
                predicates_2 = [join_graph.vertices[alias_2].most_selective_predicates[join_attribute_2][0]]

            predicates_3 = [None]
            if join_attribute_3 not in join_graph.vertices[alias_3].most_selective_predicates:
                predicates_3 = [None]
            elif len(join_graph.vertices[alias_3].most_selective_predicates[join_attribute_3]) > 0:
                predicates_3 = [join_graph.vertices[alias_3].most_selective_predicates[join_attribute_3][0]]

            predicates_4 = [None]
            if join_attribute_4 not in join_graph.vertices[alias_4].most_selective_predicates:
                predicates_4 = [None]
            elif len(join_graph.vertices[alias_4].most_selective_predicates[join_attribute_4]) > 0:
                predicates_4 = [join_graph.vertices[alias_4].most_selective_predicates[join_attribute_4][0]]

            predicates_5 = [None]
            if join_attribute_5 not in join_graph.vertices[alias_5].most_selective_predicates:
                predicates_5 = [None]
            elif len(join_graph.vertices[alias_5].most_selective_predicates[join_attribute_5]) > 0:
                predicates_5 = [join_graph.vertices[alias_5].most_selective_predicates[join_attribute_5][0]]

            for pred_i_1, predicate_1 in enumerate(predicates_1):
                for pred_i_2, predicate_2 in enumerate(predicates_2):
                    for pred_i_3, predicate_3 in enumerate(predicates_3):
                        for pred_i_4, predicate_4 in enumerate(predicates_4):
                            for pred_i_5, predicate_5 in enumerate(predicates_5):

                                if predicate_1 is None:
                                    data_var_1 = None
                                    bucket_mcv_id_1 = None
                                    is_mcv_1 = True
                                else:
                                    if isinstance(predicate_1, EqualityPredicate):
                                        is_mcv_1 = True
                                        bucket_mcv_id_1: int | None = predicate_1.mcv_id
                                    else:  # InequalityPredicate
                                        is_mcv_1 = False
                                        bucket_mcv_id_1: int | None = predicate_1.range_id
                                    data_var_1: str = predicate_1.col_id

                                if predicate_2 is None:
                                    data_var_2 = None
                                    bucket_mcv_id_2 = None
                                    is_mcv_2 = True
                                else:
                                    if isinstance(predicate_2, EqualityPredicate):
                                        is_mcv_2 = True
                                        bucket_mcv_id_2: int | None = predicate_2.mcv_id
                                    else:  # InequalityPredicate
                                        is_mcv_2 = False
                                        bucket_mcv_id_2: int | None = predicate_2.range_id
                                    data_var_2: str = predicate_2.col_id

                                if predicate_3 is None:
                                    data_var_3 = None
                                    bucket_mcv_id_3 = None
                                    is_mcv_3 = True
                                else:
                                    if isinstance(predicate_3, EqualityPredicate):
                                        is_mcv_3 = True
                                        bucket_mcv_id_3: int | None = predicate_3.mcv_id
                                    else:  # InequalityPredicate
                                        is_mcv_3 = False
                                        bucket_mcv_id_3: int | None = predicate_3.range_id
                                    data_var_3: str = predicate_3.col_id

                                if predicate_4 is None:
                                    data_var_4 = None
                                    bucket_mcv_id_4 = None
                                    is_mcv_4 = True
                                else:
                                    if isinstance(predicate_4, EqualityPredicate):
                                        is_mcv_4 = True
                                        bucket_mcv_id_4: int | None = predicate_4.mcv_id
                                    else:  # InequalityPredicate
                                        is_mcv_4 = False
                                        bucket_mcv_id_4: int | None = predicate_4.range_id
                                    data_var_4: str = predicate_4.col_id

                                if predicate_5 is None:
                                    data_var_5 = None
                                    bucket_mcv_id_5 = None
                                    is_mcv_5 = True
                                else:
                                    if isinstance(predicate_5, EqualityPredicate):
                                        is_mcv_5 = True
                                        bucket_mcv_id_5: int | None = predicate_5.mcv_id
                                    else:  # InequalityPredicate
                                        is_mcv_5 = False
                                        bucket_mcv_id_5: int | None = predicate_5.range_id
                                    data_var_5: str = predicate_5.col_id

                                data_var_1 = data_var_1.lower() if data_var_1 is not None else None
                                data_var_2 = data_var_2.lower() if data_var_2 is not None else None
                                data_var_3 = data_var_3.lower() if data_var_3 is not None else None
                                data_var_4 = data_var_4.lower() if data_var_4 is not None else None
                                data_var_5 = data_var_5.lower() if data_var_5 is not None else None

                                estimate, runtime, _, _, _, _, _ = estimate_5_way_inner_product(
                                    relation_1.lower(),
                                    relation_2.lower(),
                                    relation_3.lower(),
                                    relation_4.lower(),
                                    relation_5.lower(),
                                    join_attribute_1.lower(),
                                    join_attribute_2.lower(),
                                    join_attribute_3.lower(),
                                    join_attribute_4.lower(),
                                    join_attribute_5.lower(),
                                    bucket_mcv_id_1,
                                    bucket_mcv_id_2,
                                    bucket_mcv_id_3,
                                    bucket_mcv_id_4,
                                    bucket_mcv_id_5,
                                    data_var_1,
                                    data_var_2,
                                    data_var_3,
                                    data_var_4,
                                    data_var_5,
                                    is_mcv_1,
                                    is_mcv_2,
                                    is_mcv_3,
                                    is_mcv_4,
                                    is_mcv_5,
                                )
                                estimate_time += runtime

            results.append((join_pool_id, [alias_1, alias_2, alias_3, alias_4, alias_5], estimate))

        return results, estimate_time

    def compute_three_way_join_estimate_cached(
        self,
        join_graph: JoinGraph,
        three_way_join_combinations: list[tuple[int, list[AliasColPair]]],
        query_cache,
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, float]:
        """
        Compute the three-way join estimate using matrix slice caching.
        """
        from corrbound.tensor.k_way_approx import estimate_3_way_inner_product_cached

        results: DotProdStats = []
        estimate_time: float = 0.0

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

            # Get predicates efficiently
            predicates_1 = self._get_predicates_for_attribute(join_graph.vertices[alias_1], join_attribute_1)
            predicates_2 = self._get_predicates_for_attribute(join_graph.vertices[alias_2], join_attribute_2)
            predicates_3 = self._get_predicates_for_attribute(join_graph.vertices[alias_3], join_attribute_3)

            estimates: list[int] = []

            for predicate_1 in predicates_1:
                for predicate_2 in predicates_2:
                    for predicate_3 in predicates_3:
                        # Extract predicate info efficiently
                        data_var_1, bucket_mcv_id_1, is_mcv_1 = self._extract_predicate_info(predicate_1)
                        data_var_2, bucket_mcv_id_2, is_mcv_2 = self._extract_predicate_info(predicate_2)
                        data_var_3, bucket_mcv_id_3, is_mcv_3 = self._extract_predicate_info(predicate_3)

                        estimate, runtime, _, _, _ = estimate_3_way_inner_product_cached(
                            relation_1.lower(),
                            relation_2.lower(),
                            relation_3.lower(),
                            join_attribute_1.lower(),
                            join_attribute_2.lower(),
                            join_attribute_3.lower(),
                            bucket_mcv_id_1,
                            bucket_mcv_id_2,
                            bucket_mcv_id_3,
                            data_var_1,
                            data_var_2,
                            data_var_3,
                            is_mcv_1,
                            is_mcv_2,
                            is_mcv_3,
                            query_cache,  # Pass the shared cache!
                        )
                        estimate_time += runtime
                        estimates.append(estimate)

            estimate = min(estimates)  # take the min of the estimates
            results.append((join_pool_id, [alias_1, alias_2, alias_3], estimate))

        return results, estimate_time

    def compute_four_way_join_estimate_cached(
        self,
        join_graph: JoinGraph,
        four_way_join_combinations: list[tuple[int, list[AliasColPair]]],
        query_cache,
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, float]:
        """
        Compute the four-way join estimate using matrix slice caching.
        """
        from corrbound.tensor.k_way_approx import estimate_4_way_inner_product_cached

        results: DotProdStats = []
        estimate_time: float = 0.0

        for join_pool_id, alias_col_pairs in four_way_join_combinations:
            alias_1: str = alias_col_pairs[0][0]
            alias_2: str = alias_col_pairs[1][0]
            alias_3: str = alias_col_pairs[2][0]
            alias_4: str = alias_col_pairs[3][0]

            relation_1: str = join_graph.vertices[alias_1].relation_name
            relation_2: str = join_graph.vertices[alias_2].relation_name
            relation_3: str = join_graph.vertices[alias_3].relation_name
            relation_4: str = join_graph.vertices[alias_4].relation_name

            join_attribute_1: str = alias_col_pairs[0][1]
            join_attribute_2: str = alias_col_pairs[1][1]
            join_attribute_3: str = alias_col_pairs[2][1]
            join_attribute_4: str = alias_col_pairs[3][1]

            # Get predicates efficiently
            predicates_1 = self._get_predicates_for_attribute(join_graph.vertices[alias_1], join_attribute_1)
            predicates_2 = self._get_predicates_for_attribute(join_graph.vertices[alias_2], join_attribute_2)
            predicates_3 = self._get_predicates_for_attribute(join_graph.vertices[alias_3], join_attribute_3)
            predicates_4 = self._get_predicates_for_attribute(join_graph.vertices[alias_4], join_attribute_4)

            estimates: list[int] = []

            for predicate_1 in predicates_1:
                for predicate_2 in predicates_2:
                    for predicate_3 in predicates_3:
                        for predicate_4 in predicates_4:
                            # Extract predicate info efficiently
                            data_var_1, bucket_mcv_id_1, is_mcv_1 = self._extract_predicate_info(predicate_1)
                            data_var_2, bucket_mcv_id_2, is_mcv_2 = self._extract_predicate_info(predicate_2)
                            data_var_3, bucket_mcv_id_3, is_mcv_3 = self._extract_predicate_info(predicate_3)
                            data_var_4, bucket_mcv_id_4, is_mcv_4 = self._extract_predicate_info(predicate_4)

                            estimate, runtime, _, _, _, _ = estimate_4_way_inner_product_cached(
                                relation_1.lower(),
                                relation_2.lower(),
                                relation_3.lower(),
                                relation_4.lower(),
                                join_attribute_1.lower(),
                                join_attribute_2.lower(),
                                join_attribute_3.lower(),
                                join_attribute_4.lower(),
                                bucket_mcv_id_1,
                                bucket_mcv_id_2,
                                bucket_mcv_id_3,
                                bucket_mcv_id_4,
                                data_var_1,
                                data_var_2,
                                data_var_3,
                                data_var_4,
                                is_mcv_1,
                                is_mcv_2,
                                is_mcv_3,
                                is_mcv_4,
                                query_cache,  # Pass the shared cache!
                            )
                            estimate_time += runtime
                            estimates.append(estimate)

            estimate = min(estimates)  # take the min of the estimates
            results.append((join_pool_id, [alias_1, alias_2, alias_3, alias_4], estimate))

        return results, estimate_time

    def compute_five_way_join_estimate_cached(
        self,
        join_graph: JoinGraph,
        five_way_join_combinations: list[tuple[int, list[AliasColPair]]],
        query_cache,
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, float]:
        """
        Compute the five-way join estimate using matrix slice caching.
        """
        from corrbound.tensor.k_way_approx import estimate_5_way_inner_product_cached

        results: DotProdStats = []
        estimate_time: float = 0.0

        for join_pool_id, alias_col_pairs in five_way_join_combinations:
            alias_1: str = alias_col_pairs[0][0]
            alias_2: str = alias_col_pairs[1][0]
            alias_3: str = alias_col_pairs[2][0]
            alias_4: str = alias_col_pairs[3][0]
            alias_5: str = alias_col_pairs[4][0]

            relation_1: str = join_graph.vertices[alias_1].relation_name
            relation_2: str = join_graph.vertices[alias_2].relation_name
            relation_3: str = join_graph.vertices[alias_3].relation_name
            relation_4: str = join_graph.vertices[alias_4].relation_name
            relation_5: str = join_graph.vertices[alias_5].relation_name

            join_attribute_1: str = alias_col_pairs[0][1]
            join_attribute_2: str = alias_col_pairs[1][1]
            join_attribute_3: str = alias_col_pairs[2][1]
            join_attribute_4: str = alias_col_pairs[3][1]
            join_attribute_5: str = alias_col_pairs[4][1]

            # Get predicates efficiently
            predicates_1 = self._get_predicates_for_attribute(join_graph.vertices[alias_1], join_attribute_1)
            predicates_2 = self._get_predicates_for_attribute(join_graph.vertices[alias_2], join_attribute_2)
            predicates_3 = self._get_predicates_for_attribute(join_graph.vertices[alias_3], join_attribute_3)
            predicates_4 = self._get_predicates_for_attribute(join_graph.vertices[alias_4], join_attribute_4)
            predicates_5 = self._get_predicates_for_attribute(join_graph.vertices[alias_5], join_attribute_5)

            estimates: list[int] = []

            for predicate_1 in predicates_1:
                for predicate_2 in predicates_2:
                    for predicate_3 in predicates_3:
                        for predicate_4 in predicates_4:
                            for predicate_5 in predicates_5:
                                # Extract predicate info efficiently
                                data_var_1, bucket_mcv_id_1, is_mcv_1 = self._extract_predicate_info(predicate_1)
                                data_var_2, bucket_mcv_id_2, is_mcv_2 = self._extract_predicate_info(predicate_2)
                                data_var_3, bucket_mcv_id_3, is_mcv_3 = self._extract_predicate_info(predicate_3)
                                data_var_4, bucket_mcv_id_4, is_mcv_4 = self._extract_predicate_info(predicate_4)
                                data_var_5, bucket_mcv_id_5, is_mcv_5 = self._extract_predicate_info(predicate_5)

                                estimate, runtime, _, _, _, _, _ = estimate_5_way_inner_product_cached(
                                    relation_1.lower(),
                                    relation_2.lower(),
                                    relation_3.lower(),
                                    relation_4.lower(),
                                    relation_5.lower(),
                                    join_attribute_1.lower(),
                                    join_attribute_2.lower(),
                                    join_attribute_3.lower(),
                                    join_attribute_4.lower(),
                                    join_attribute_5.lower(),
                                    bucket_mcv_id_1,
                                    bucket_mcv_id_2,
                                    bucket_mcv_id_3,
                                    bucket_mcv_id_4,
                                    bucket_mcv_id_5,
                                    data_var_1,
                                    data_var_2,
                                    data_var_3,
                                    data_var_4,
                                    data_var_5,
                                    is_mcv_1,
                                    is_mcv_2,
                                    is_mcv_3,
                                    is_mcv_4,
                                    is_mcv_5,
                                    query_cache,  # Pass the shared cache!
                                )
                                estimate_time += runtime
                                estimates.append(estimate)

            estimate = min(estimates)  # take the min of the estimates
            results.append((join_pool_id, [alias_1, alias_2, alias_3, alias_4, alias_5], estimate))

        return results, estimate_time

    def compute_two_way_join_estimate_cached(
        self,
        join_graph: JoinGraph,
        two_way_join_combinations: list[tuple[int, list[AliasColPair]]],
        two_way_cache,
        compute_true_join_size: bool = False,
    ) -> tuple[DotProdStats, float]:
        """
        Compute the two-way join estimate using matrix slice caching.
        """
        results: DotProdStats = []
        estimate_time: float = 0.0

        for join_pool_id, alias_col_pairs in two_way_join_combinations:
            alias_1: str = alias_col_pairs[0][0]
            alias_2: str = alias_col_pairs[1][0]
            relation_1: str = join_graph.vertices[alias_1].relation_name
            relation_2: str = join_graph.vertices[alias_2].relation_name
            join_attribute_1: str = alias_col_pairs[0][1]
            join_attribute_2: str = alias_col_pairs[1][1]

            # Get predicates efficiently
            predicates_1 = self._get_predicates_for_attribute(join_graph.vertices[alias_1], join_attribute_1)
            predicates_2 = self._get_predicates_for_attribute(join_graph.vertices[alias_2], join_attribute_2)

            estimates: list[float] = []

            for pred_1 in predicates_1:
                for pred_2 in predicates_2:
                    # Extract predicate info efficiently
                    pred_data_var_1, pred_bucket_mcv_id_1, pred_is_mcv_1 = self._extract_predicate_info(pred_1)
                    pred_data_var_2, pred_bucket_mcv_id_2, pred_is_mcv_2 = self._extract_predicate_info(pred_2)

                    estimate, runtime, _, _ = estimate_2_way_inner_product_cached(
                        relation_1.lower(),
                        relation_2.lower(),
                        join_attribute_1.lower(),
                        join_attribute_2.lower(),
                        pred_bucket_mcv_id_1,
                        pred_bucket_mcv_id_2,
                        pred_data_var_1,
                        pred_data_var_2,
                        two_way_cache,  # Pass the 2-way cache!
                        pred_is_mcv_1,
                        pred_is_mcv_2,
                    )
                    estimate_time += runtime
                    estimates.append(estimate)

            estimate = min(estimates)  # take the min of the estimates
            results.append((join_pool_id, [alias_1, alias_2], estimate))

        return results, estimate_time

    def _get_predicates_for_attribute(self, vertex, join_attribute: str) -> list:
        """Candidate predicates (None = unconstrained vector) for one join column of a vertex."""
        if self.variant == "all":
            return list(vertex.equalities) + list(vertex.inequalities) + [None]
        if join_attribute not in vertex.most_selective_predicates:
            return [None]
        elif len(vertex.most_selective_predicates[join_attribute]) > 0:
            return [vertex.most_selective_predicates[join_attribute][0]]
        else:
            return [None]

    def _extract_predicate_info(self, predicate) -> tuple:
        """Helper to extract predicate information efficiently"""
        if predicate is None:
            return (None, None, True)

        if isinstance(predicate, EqualityPredicate):
            is_mcv = True
            bucket_mcv_id = predicate.mcv_id
        else:  # InequalityPredicate
            is_mcv = False
            bucket_mcv_id = predicate.range_id

        if bucket_mcv_id is None:
            # value outside the MCV list / no histogram bucket: no conditioned vector exists,
            # use the unconstrained vector (an upper bound)
            return (None, None, True)

        data_var = predicate.col_id.lower() if predicate.col_id is not None else None
        return (data_var, bucket_mcv_id, is_mcv)
