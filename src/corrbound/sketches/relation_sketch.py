# pyright: reportMissingTypeStubs=false

from collections import defaultdict
import torch

from duckdb import DuckDBPyConnection

from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.acyclic.join_graph.predicate import EqualityPredicate, InequalityPredicate
from corrbound.acyclic.join_graph.vertex import Vertex
from corrbound.config.benchmark_schema import BenchmarkSchema
from corrbound.duckdb_adapter.duckdb_manager import DatabaseManager
from corrbound.sketches.hash_functions import BinHash, SignHash
from corrbound.sketches.predicate_fast_AMS import PredicateSketchMatrix
from corrbound.sketches.equi_width_histogram import EquiWidthBucketHistogram
from corrbound.sketches.mcvs import MCVs


class RelationSketch:
    """
    Maintains sketches for a relation with multiple predicate attributes.
    For each predicate attribute, maintains a 3D matrix of sketches.
    """

    def __init__(
        self,
        db_manager: DatabaseManager,
        relation_name: str,
        join_attribute: str,
        benchmark_schema: BenchmarkSchema,
        # range_predicate_attributes: list[str],
        # equality_predicate_attributes: list[str],
        # mcvs: dict[str, MCVs],  # attribute name -> list of MCVs
        # histograms: dict[str, EquiWidthBucketHistogram],  # attribute name -> histogram
        sign_hashes: list[SignHash],  # global hash function for the same join
        bin_hash: BinHash,  # global hash function for the same join
        num_estimates: int,
        bins: int,
        sketch_num_mcvs: int,
    ):
        """
        Initialize sketches for a relation with predicate attributes.

        Args:
            histograms: Dictionary mapping attribute names to their histograms
            num_estimates: Number of independent sketches for median trick
            bins: Number of bins in each count sketch
            k_sign: k-wise independence for sign hash functions
            k_bin: k-wise independence for bin hash functions
        """

        self.num_estimates: int = num_estimates
        self.bins: int = bins
        self.sign_hashes: list[SignHash] = sign_hashes
        self.bin_hash: BinHash = bin_hash
        self.sketch_num_mcvs: int = sketch_num_mcvs

        self.relation_name: str = relation_name
        self.join_attribute: str = join_attribute
        self.benchmark_schema: BenchmarkSchema = benchmark_schema
        # self.range_predicate_attributes: list[str] = range_predicate_attributes
        # self.equality_predicate_attributes: list[str] = equality_predicate_attributes
        # self.mcvs: dict[str, MCVs] = mcvs
        # self.histograms: dict[str, EquiWidthBucketHistogram] = histograms

        self.histogram_sketch_matrices: dict[str, PredicateSketchMatrix] = {}
        self.mcv_sketch_matrices: dict[str, PredicateSketchMatrix] = {}

        # create a sketch matrix without any predicates
        self.base_sketch_matrix: torch.Tensor = self._create_sketch_matrix_base(db_manager)

        # create for each range predicate attribute the histogram
        # for each bucket, id, (lower, upper], compute the distinct values and their frequencies
        # then, create a sketch matrix and add the values with their frequencies to the sketch
        self._create_sketch_matrix_for_range_attributes(db_manager)

        # for each equality attribute, create a sketch matrix
        # get the MCVs using SQL
        # for each MCV, create a sketch matrix
        # get the distinct values and their frequencies using SQL
        # add the values with their frequencies to the corresponding sketch matrix
        # also need to create the histogram for the equality attribute as above
        # we want to also store the selectivity of each bucket
        self._create_sketch_matrix_for_equality_attributes(db_manager)

    def _create_sketch_matrix_base(self, db_manager: DatabaseManager) -> torch.Tensor:
        con: DuckDBPyConnection = db_manager.create_or_load_db(read_only=True)

        # create a sketch matrix for the attribute
        sketch_matrix = PredicateSketchMatrix(
            num_buckets=1,
            num_estimates=self.num_estimates,
            bins=self.bins,
        )
        sql = f"""
        SELECT
            {self.join_attribute} as join_attribute,
            COUNT(*) as frequency
        FROM {self.relation_name}
        GROUP BY {self.join_attribute}
        """
        degree_sequence = con.execute(sql).fetchnumpy()

        degs = torch.tensor(degree_sequence["join_attribute"], dtype=torch.int64)
        freqs = torch.tensor(degree_sequence["frequency"], dtype=torch.int64)

        sketch_matrix.add_values_with_frequencies(0, degs, freqs, self.sign_hashes, self.bin_hash)

        con.close()
        return sketch_matrix.get_matrix(0)

    def _create_sketch_matrix_for_equality_attributes(self, db_manager: DatabaseManager):
        con: DuckDBPyConnection = db_manager.create_or_load_db(read_only=True)

        equality_predicate_variables = (
            self.benchmark_schema["equality_predicate_variables"][self.relation_name]
            if self.relation_name in self.benchmark_schema["equality_predicate_variables"]
            else []
        )

        for predicate_attr in equality_predicate_variables:
            # get the MCV list from the database
            # make sure that the MCV list is sorted by mcv id, i.e., bucket id
            mcv_list_sql = f"""
            SELECT
                mcv_id,
                {predicate_attr} as mcv_value
            FROM {self.relation_name}_{predicate_attr}_mcv
            WHERE mcv_id <= {self.sketch_num_mcvs}
            ORDER BY mcv_id ASC
            """
            mcv_list_sequence = con.execute(mcv_list_sql).fetchall()

            # get the largest mcv_id
            largest_mcv_id = max(m_id for m_id, _ in mcv_list_sequence)

            # create a sketch matrix for the attribute
            sketch_matrix = PredicateSketchMatrix(
                num_buckets=largest_mcv_id + 1,
                num_estimates=self.num_estimates,
                bins=self.bins,
            )

            for mcv_id, mcv_value in mcv_list_sequence:
                # get the value type from the benchmark schema
                value_type = self.benchmark_schema["relations"][self.relation_name][predicate_attr]
                predicate = EqualityPredicate(predicate_attr, mcv_value, value_type)

                sql = f"""
                SELECT
                    {self.join_attribute} as join_attribute,
                    COUNT(*) as frequency
                FROM {self.relation_name}
                WHERE {predicate.to_sql(self.relation_name)}
                GROUP BY {self.join_attribute}
                """
                degree_sequence = con.execute(sql).fetchnumpy()

                degs = torch.tensor(degree_sequence["join_attribute"], dtype=torch.int64)
                freqs = torch.tensor(degree_sequence["frequency"], dtype=torch.int64)

                sketch_matrix.add_values_with_frequencies(mcv_id, degs, freqs, self.sign_hashes, self.bin_hash)

            self.mcv_sketch_matrices[predicate_attr] = sketch_matrix

        con.close()

    def _create_sketch_matrix_for_range_attributes(self, db_manager: DatabaseManager):
        con: DuckDBPyConnection = db_manager.create_or_load_db(read_only=True)

        # create a sketch matrix for each range predicate attribute
        range_predicate_variables = (
            self.benchmark_schema["range_predicate_variables"][self.relation_name]
            if self.relation_name in self.benchmark_schema["range_predicate_variables"]
            else []
        )
        for attr in range_predicate_variables:
            # get the histogram from the database
            histogram_sql = f"""
            SELECT
                bucket_id,
                lower_bound,
                upper_bound
            FROM {self.relation_name}_{attr}_histogram
            WHERE NOT (lower_bound IS NULL AND upper_bound IS NULL)
            ORDER BY bucket_id
            """
            histogram_sequence = con.execute(histogram_sql).fetchall()

            # get the largest bucket_id
            largest_bucket_id = max(bucket_id for bucket_id, _, _ in histogram_sequence)

            # create a sketch matrix for the attribute
            sketch_matrix = PredicateSketchMatrix(
                num_buckets=largest_bucket_id + 1,
                num_estimates=self.num_estimates,
                bins=self.bins,
            )

            for bucket_id, lower_bound, upper_bound in histogram_sequence:
                value_type = self.benchmark_schema["relations"][self.relation_name][attr]
                predicate = InequalityPredicate(
                    attr,
                    value_type=value_type,
                    left_value=lower_bound,
                    right_value=upper_bound,
                    left_inclusive=True,
                    right_inclusive=True,
                )
                sql = f"""
                SELECT
                    {self.join_attribute} as join_attribute,
                    COUNT(*) as frequency
                FROM {self.relation_name}
                WHERE {predicate.to_sql(self.relation_name)}
                GROUP BY {self.join_attribute}
                """
                degree_sequence = con.execute(sql).fetchnumpy()

                degs = torch.tensor(degree_sequence["join_attribute"], dtype=torch.int64)
                freqs = torch.tensor(degree_sequence["frequency"], dtype=torch.int64)

                sketch_matrix.add_values_with_frequencies(bucket_id, degs, freqs, self.sign_hashes, self.bin_hash)

            self.histogram_sketch_matrices[attr] = sketch_matrix

        con.close()

    def get_sketch_matrix_by_predicates(self, vertex: Vertex) -> torch.Tensor:
        """
        Get a sketch matrix based on predicate selections.

        Args:
            equality_predicates: List of equality predicates
            range_predicates: List of range predicates

        Returns:
            Sketch matrix as a 2D tensor [estimates, bins]
        """
        if self.join_attribute not in vertex.most_selective_predicates:
            return self.base_sketch_matrix.to(torch.int32)

        # try out every predicate in the list of most selective predicates
        for most_selective_predicate in vertex.most_selective_predicates[self.join_attribute]:

            if isinstance(most_selective_predicate, EqualityPredicate):
                mcv_sketch_matrix = self.mcv_sketch_matrices[most_selective_predicate.col_id].get_matrix(
                    most_selective_predicate.mcv_id
                )
                if mcv_sketch_matrix is not None:
                    return mcv_sketch_matrix
            elif isinstance(most_selective_predicate, InequalityPredicate):
                histogram_sketch_matrix = self.histogram_sketch_matrices[most_selective_predicate.col_id].get_matrix(
                    most_selective_predicate.range_id
                )
                if histogram_sketch_matrix is not None:
                    return histogram_sketch_matrix

        return self.base_sketch_matrix.to(torch.int32)
