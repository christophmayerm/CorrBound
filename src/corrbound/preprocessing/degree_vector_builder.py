"""
Degree Vector Builder for cardinality estimation.
Supports STATS and JOBLight datasets.
"""

import os
import copy
import pickle
from typing import Dict, List, Tuple, Any, Optional
from itertools import combinations

import duckdb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import svds
from tqdm import tqdm

from .config import get_config, DatasetConfig


def _contains_colons(string: Any) -> bool:
    """Check if a string contains colons (used for date detection)."""
    try:
        if ":" in str(string):
            return True
    except:
        pass
    return False


def _dict_to_vector(
    dict_: Dict[int, int],
    domain_size: int,
    offset: int
) -> np.ndarray:
    """Convert a dictionary of counts to a dense vector."""
    vector = np.zeros(domain_size, dtype=int)
    for key, value in dict_.items():
        vector[key + offset] = value
    return vector


class DegreeVectorBuilder:
    """
    Build degree vectors for cardinality estimation.

    This class handles the preprocessing pipeline for building degree vectors
    from database statistics, including MCV (Most Common Values) and histogram
    bucket processing.

    Supports both STATS and JOBLight datasets.

    Example:
        with DegreeVectorBuilder(
            dataset="stats",
            db_path="stats.db",
            mcv_path="data/mcv_stats"
        ) as builder:
            vectors = builder.build_vectors()
            reduced, weights, matrices = builder.tensor_decomp_greedy(vectors, R=15000)
            optimized = builder.optimize_storage(reduced)
            builder.save(optimized, "output.pkl")
    """

    def __init__(
        self,
        dataset: str,
        db_path: str,
        mcv_path: str,
    ):
        """
        Initialize the DegreeVectorBuilder.

        Args:
            dataset: Dataset name ("stats" or "joblight")
            db_path: Path to the DuckDB database file
            mcv_path: Path to the directory containing MCV/histogram CSV files
        """
        self.dataset = dataset.lower()
        self.db_path = db_path
        self.mcv_path = mcv_path
        self.config: DatasetConfig = get_config(dataset)
        self.con: Optional[duckdb.DuckDBPyConnection] = None
        self._db_module = None

    def _get_db_module(self):
        """Lazy load the appropriate database module."""
        if self._db_module is None:
            if self.dataset == "stats":
                from corrbound.tensor import db_stats as db
            else:
                from corrbound.tensor import db_joblight as db
            self._db_module = db
        return self._db_module

    def _connect(self):
        """Establish database connection."""
        if self.con is None:
            self.con = duckdb.connect(self.db_path)

    def close(self):
        """Close the database connection."""
        if self.con is not None:
            self.con.close()
            self.con = None

    def __enter__(self):
        """Context manager entry."""
        self._connect()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False

    def _discover_files(self) -> Tuple[List[str], List[str]]:
        """
        Discover MCV and histogram CSV files in the mcv_path directory.

        Returns:
            Tuple of (mcv_files, histogram_files)
        """
        all_files = os.listdir(self.mcv_path)
        csv_files = [f for f in all_files if f.endswith(".csv")]

        files_mcv = [f for f in csv_files if "mcv" in f.lower()]
        files_hist = [f for f in csv_files if "histogram" in f.lower()]

        return files_mcv, files_hist

    def _parse_filename(self, filename: str) -> Tuple[str, str]:
        """
        Parse a filename to extract relation and data variable.

        Args:
            filename: The CSV filename (e.g., "stats_posts_score_mcv.csv")

        Returns:
            Tuple of (relation, data_variable)
        """
        # Remove extension and prefix
        base = filename.replace(".csv", "")
        prefix = self.config.file_prefix

        if base.lower().startswith(prefix.lower()):
            base = base[len(prefix):]

        # Remove the type suffix (mcv or histogram)
        parts = base.split("_")
        if parts[-1].lower() in ["mcv", "histogram"]:
            parts = parts[:-1]

        # Get all known relation names from config
        known_relations = set()
        for join_var_relations in self.config.join_variables.values():
            known_relations.update(join_var_relations.keys())

        # Try to match against known relations (try longer prefixes first)
        for i in range(len(parts), 0, -1):
            candidate = "_".join(parts[:i])
            if candidate.lower() in {r.lower() for r in known_relations}:
                relation = candidate
                data_var = "_".join(parts[i:]) if i < len(parts) else ""
                return relation, data_var

        # Fallback: first part is relation, rest is data_var
        relation = parts[0]
        data_var = "_".join(parts[1:]) if len(parts) > 1 else parts[0]

        return relation, data_var

    def _get_degree_vector_mcv(
        self,
        relation: str,
        join_variable: str,
        data_variable: str,
        value: Any,
        domain_size: int,
        offset: int,
        string: bool = False,
    ) -> np.ndarray:
        """Get degree vector for an MCV value."""
        db = self._get_db_module()
        return db.get_degree_vector_relation_mcv(
            self.con,
            relation,
            join_variable,
            data_variable,
            value,
            domain_size,
            offset,
            string=string,
        )

    def _get_degree_vector_histogram(
        self,
        relation: str,
        join_variable: str,
        data_variable: str,
        lower: Any,
        upper: Any,
        domain_size: int,
        offset: int,
        string: bool = False,
        unbounded: bool = False,
        largest_bucket: bool = False,
    ) -> np.ndarray:
        """Get degree vector for a histogram bucket."""
        db = self._get_db_module()
        return db.get_degree_vector_relation_histogram_bucket(
            self.con,
            relation,
            join_variable,
            data_variable,
            lower,
            upper,
            domain_size,
            offset,
            string=string,
            largest_bucket=largest_bucket,
            unbounded=unbounded,
        )

    def build_vectors(self) -> Dict[str, Dict[Tuple[str, str], Dict]]:
        """
        Build degree vectors from MCV and histogram files.

        Returns:
            Dictionary structured as:
            {
                join_var: {
                    (relation, join_attr): {
                        "vectors": List[csr_matrix],
                        "X": csr_matrix,
                        "map_mcv_to_rows": Dict,
                        "map_unconstrained_relation": Dict
                    }
                }
            }
        """
        self._connect()

        files_mcv, files_hist = self._discover_files()
        join_vars = list(self.config.join_variables.keys())

        dict_vectors: Dict[str, Dict] = {}

        # Create progress bar for join variables
        for join_var in tqdm(join_vars, desc="Processing join variables"):
            dict_vectors[join_var] = {}
            relations = list(self.config.join_variables[join_var].keys())
            domain_size = self.config.domain_sizes_join_variables[join_var][2]
            offset = self.config.shift_domain_variables[join_var]

            for relation in tqdm(relations, desc=f"  Relations for {join_var}", leave=False):
                join_attributes = self.config.join_variables[join_var][relation]

                for join_attribute in join_attributes:
                    X: List[csr_matrix] = []
                    map_mcv_to_rows: Dict = {}
                    map_unconstrained_relation: Dict = {}
                    counter = 0

                    rel_key = (relation.lower(), join_attribute.lower())

                    # Process MCV files for this relation
                    for f in files_mcv:
                        parsed_relation, data_var = self._parse_filename(f)

                        if parsed_relation.lower() == relation.lower():
                            df = pd.read_csv(os.path.join(self.mcv_path, f))

                            for _, row in df.iterrows():
                                bucket_mcv_id = row["mcv_id"]
                                value = row["value"]

                                vector = self._get_degree_vector_mcv(
                                    relation,
                                    join_attribute,
                                    data_var,
                                    value,
                                    domain_size,
                                    offset,
                                )

                                map_mcv_to_rows[(data_var.lower(), int(bucket_mcv_id), True)] = counter
                                if pd.isna(value):
                                    map_unconstrained_relation[rel_key] = counter

                                vector = csr_matrix(vector)
                                X.append(vector)
                                counter += 1

                    # Track last data_var for unbounded vector
                    last_data_var = None
                    last_lower = None
                    last_upper = None
                    last_string = False

                    # Process histogram files for this relation
                    for f in files_hist:
                        parsed_relation, data_var = self._parse_filename(f)

                        if parsed_relation.lower() == relation.lower():
                            df = pd.read_csv(os.path.join(self.mcv_path, f))

                            for _, row in df.iterrows():
                                bucket_mcv_id = row["bucket_id"]
                                lower = row["lower_bound"]
                                upper = row["upper_bound"]

                                string = _contains_colons(lower) or _contains_colons(upper)
                                unbounded = False

                                if pd.isna(lower) and pd.isna(upper):
                                    largest_bucket = True
                                else:
                                    largest_bucket = False

                                vector = self._get_degree_vector_histogram(
                                    relation,
                                    join_attribute,
                                    data_var,
                                    lower,
                                    upper,
                                    domain_size,
                                    offset,
                                    string=string,
                                    unbounded=unbounded,
                                    largest_bucket=largest_bucket,
                                )

                                vector = csr_matrix(vector)
                                X.append(vector)
                                map_mcv_to_rows[(data_var.lower(), int(bucket_mcv_id), False)] = counter

                                last_data_var = data_var
                                last_lower = lower
                                last_upper = upper
                                last_string = string
                                counter += 1

                    # Add unbounded vector (full relation)
                    if last_data_var is not None:
                        vector = self._get_degree_vector_histogram(
                            relation,
                            join_attribute,
                            last_data_var,
                            last_lower,
                            last_upper,
                            domain_size,
                            offset,
                            string=last_string,
                            unbounded=True,
                            largest_bucket=False,
                        )
                        vector = csr_matrix(vector)
                        X.append(vector)
                        # Bucket ID set to -1 for unbounded
                        map_mcv_to_rows[("", -1, False)] = counter
                        map_unconstrained_relation[rel_key] = counter
                        counter += 1

                    if X:
                        dict_vectors[join_var][rel_key] = {
                            "vectors": X,
                            "X": vstack(X),
                            "map_mcv_to_rows": map_mcv_to_rows,
                            "map_unconstrained_relation": map_unconstrained_relation,
                        }

        return dict_vectors

    def tensor_decomp_greedy(
        self,
        dict_vectors: Dict,
        R: int = 15000,
    ) -> Tuple[Dict, np.ndarray, List]:
        """
        Perform greedy tensor decomposition to reduce dimensionality.

        Args:
            dict_vectors: Dictionary of degree vectors from build_vectors()
            R: Number of columns to keep (dimensionality reduction target)

        Returns:
            Tuple of (reduced_dict_vectors, col_weights, matrices)
        """
        join_vars = list(dict_vectors.keys())
        dict_vectors_copy = copy.deepcopy(dict_vectors)

        col_weights_out = None
        matrices_out = None

        for join_var in tqdm(join_vars, desc="Tensor decomposition"):
            matrices = []
            for k, v in dict_vectors[join_var].items():
                matrices.append(v["X"])

            if not matrices:
                continue

            col_sums = np.zeros((len(matrices), matrices[0].shape[1]))

            for i in range(len(matrices)):
                col_sums[i] = matrices[i].sum(axis=0)

            # Generate combinations for weighting
            n_matrices = len(matrices)
            combs_6 = list(combinations(range(n_matrices), min(6, n_matrices)))
            combs_5 = list(combinations(range(n_matrices), min(5, n_matrices)))
            combs_4 = list(combinations(range(n_matrices), min(4, n_matrices)))
            combs_3 = list(combinations(range(n_matrices), min(3, n_matrices)))

            combs = [combs_6, combs_5, combs_4, combs_3]

            col_weights = np.zeros(matrices[0].shape[1])

            for comb in combs:
                for c in comb:
                    row_idx = list(c)
                    col_weights += col_sums[row_idx, :].prod(axis=0)

            # Get relation keys
            relation_keys = list(dict_vectors_copy[join_var].keys())

            # Sort by column weights
            idxs = np.argsort(col_weights)[::-1]
            idxs_include = idxs[:R]
            idxs_exclude = idxs[R:]

            # Truncation
            for relation_key in relation_keys:
                dict_vectors_copy[join_var][relation_key]["X_hat"] = csr_matrix(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_include]
                )

            # Upper bound supplements (L3, L4, L5 norms)
            for relation_key in tqdm(relation_keys, desc=f"  Computing norms for {join_var}", leave=False):
                X_excluded = dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]

                # L3 norm
                X_hat_supplement_3 = np.power(
                    X_excluded.multiply(X_excluded).multiply(X_excluded).sum(axis=1),
                    1 / 3,
                )
                dict_vectors_copy[join_var][relation_key]["X_hat_supplement_3"] = csr_matrix(X_hat_supplement_3)

                # L4 norm
                X_hat_supplement_4 = np.power(
                    X_excluded.multiply(X_excluded).multiply(X_excluded).multiply(X_excluded).sum(axis=1),
                    1 / 4,
                )
                dict_vectors_copy[join_var][relation_key]["X_hat_supplement_4"] = csr_matrix(X_hat_supplement_4)

                # L5 norm
                X_hat_supplement_5 = np.power(
                    X_excluded.multiply(X_excluded)
                    .multiply(X_excluded)
                    .multiply(X_excluded)
                    .multiply(X_excluded)
                    .sum(axis=1),
                    1 / 5,
                )
                dict_vectors_copy[join_var][relation_key]["X_hat_supplement_5"] = csr_matrix(X_hat_supplement_5)

            col_weights_out = col_weights
            matrices_out = matrices

        return dict_vectors_copy, col_weights_out, matrices_out

    def optimize_storage(self, dict_vectors: Dict) -> Dict:
        """
        Optimize storage by removing intermediate data and converting dtype.

        Args:
            dict_vectors: Dictionary from tensor_decomp_greedy()

        Returns:
            Optimized dictionary with reduced memory footprint
        """
        for join_var in tqdm(dict_vectors.keys(), desc="Optimizing storage"):
            for relation_key in dict_vectors[join_var].keys():
                # Remove original X and vectors
                try:
                    del dict_vectors[join_var][relation_key]["X"]
                    del dict_vectors[join_var][relation_key]["vectors"]
                except KeyError:
                    pass

                # Convert dtype based on dataset
                if "X_hat" in dict_vectors[join_var][relation_key]:
                    if self.dataset == "stats":
                        # STATS always uses int32
                        print(f"Converting {relation_key} to int32")
                        dict_vectors[join_var][relation_key]["X_hat"] = dict_vectors[join_var][relation_key][
                            "X_hat"
                        ].astype(np.int32)
                    else:
                        # Other datasets: use uint16 if possible
                        max_value = dict_vectors[join_var][relation_key]["X_hat"].max()
                        if max_value < 65535:
                            print(f"Converting {relation_key} to uint16")
                            dict_vectors[join_var][relation_key]["X_hat"] = dict_vectors[join_var][relation_key][
                                "X_hat"
                            ].astype(np.uint16)
                        else:
                            print(f"Max value for {relation_key} is {max_value}. No compression.")

        return dict_vectors

    def save(self, dict_vectors: Dict, output_path: str):
        """
        Save the processed vectors to a pickle file.

        Args:
            dict_vectors: Dictionary to save
            output_path: Path to output pickle file
        """
        with open(output_path, "wb") as f:
            pickle.dump(dict_vectors, f)
        print(f"Saved to {output_path}")

    def run_pipeline(
        self,
        R: int = 15000,
        output_path: Optional[str] = None,
    ) -> Dict:
        """
        Run the complete preprocessing pipeline.

        Args:
            R: Number of columns to keep in tensor decomposition
            output_path: Optional path to save the result

        Returns:
            Processed dictionary of degree vectors
        """
        print(f"Building vectors for {self.dataset} dataset...")
        vectors = self.build_vectors()

        print(f"\nPerforming tensor decomposition with R={R}...")
        reduced, weights, matrices = self.tensor_decomp_greedy(vectors, R=R)

        print("\nOptimizing storage...")
        optimized = self.optimize_storage(reduced)

        if output_path:
            self.save(optimized, output_path)
        elif output_path is None:
            # Generate default output path
            default_path = f"dict_vectors_k_way_join_{self.dataset}_{R}.pkl"
            self.save(optimized, default_path)

        return optimized

    # =========================================================================
    # Two-Way Join Methods
    # =========================================================================

    def build_vectors_two_way(self) -> Dict[str, Dict]:
        """
        Build degree vectors for two-way join estimation.

        Unlike build_vectors() which creates separate matrices per (relation, join_attr),
        this method stacks ALL relations into a single matrix per join variable.

        Returns:
            Dictionary structured as:
            {
                join_var: {
                    "X": csr_matrix (stacked),
                    "map_mcv_to_rows": {(rel, attr, data_var, bucket_id, is_mcv): row_idx},
                    "map_unconstrained_relation": {(rel, attr): row_idx}
                }
            }
        """
        self._connect()

        files_mcv, files_hist = self._discover_files()
        join_vars = list(self.config.join_variables.keys())

        dict_vectors: Dict[str, Dict] = {}

        for join_var in tqdm(join_vars, desc="Processing join variables (two-way)"):
            X: List[csr_matrix] = []
            map_mcv_to_rows: Dict = {}
            map_unconstrained_relation: Dict = {}
            counter = 0

            relations = list(self.config.join_variables[join_var].keys())
            domain_size = self.config.domain_sizes_join_variables[join_var][2]
            offset = self.config.shift_domain_variables[join_var]

            for relation in tqdm(relations, desc=f"  Relations for {join_var}", leave=False):
                join_attributes = self.config.join_variables[join_var][relation]

                # Process MCV files for this relation
                for f in files_mcv:
                    parsed_relation, data_var = self._parse_filename(f)

                    if parsed_relation.lower() == relation.lower():
                        df = pd.read_csv(os.path.join(self.mcv_path, f))

                        for join_attribute in join_attributes:
                            for _, row in df.iterrows():
                                bucket_mcv_id = row["mcv_id"]
                                value = row["value"]

                                vector = self._get_degree_vector_mcv(
                                    relation,
                                    join_attribute,
                                    data_var,
                                    value,
                                    domain_size,
                                    offset,
                                )

                                map_key = (
                                    relation.lower(),
                                    join_attribute.lower(),
                                    data_var.lower(),
                                    int(bucket_mcv_id),
                                    True,
                                )
                                map_mcv_to_rows[map_key] = counter

                                if pd.isna(value):
                                    map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter

                                vector = csr_matrix(vector)
                                X.append(vector)
                                counter += 1

                # Track for unbounded vector
                last_data_var = None
                last_lower = None
                last_upper = None
                last_string = False
                last_join_attribute = None

                # Process histogram files for this relation
                for f in files_hist:
                    parsed_relation, data_var = self._parse_filename(f)

                    if parsed_relation.lower() == relation.lower():
                        df = pd.read_csv(os.path.join(self.mcv_path, f))

                        for join_attribute in join_attributes:
                            for _, row in df.iterrows():
                                bucket_mcv_id = row["bucket_id"]
                                lower = row["lower_bound"]
                                upper = row["upper_bound"]

                                string = _contains_colons(lower) or _contains_colons(upper)
                                unbounded = False

                                if pd.isna(lower) and pd.isna(upper):
                                    largest_bucket = True
                                else:
                                    largest_bucket = False

                                vector = self._get_degree_vector_histogram(
                                    relation,
                                    join_attribute,
                                    data_var,
                                    lower,
                                    upper,
                                    domain_size,
                                    offset,
                                    string=string,
                                    unbounded=unbounded,
                                    largest_bucket=largest_bucket,
                                )

                                map_key = (
                                    relation.lower(),
                                    join_attribute.lower(),
                                    data_var.lower(),
                                    int(bucket_mcv_id),
                                    False,
                                )
                                map_mcv_to_rows[map_key] = counter

                                vector = csr_matrix(vector)
                                X.append(vector)

                                last_data_var = data_var
                                last_lower = lower
                                last_upper = upper
                                last_string = string
                                last_join_attribute = join_attribute
                                counter += 1

                # Add unbounded vector for this relation (one per relation)
                if last_data_var is not None and last_join_attribute is not None:
                    vector = self._get_degree_vector_histogram(
                        relation,
                        last_join_attribute,
                        last_data_var,
                        last_lower,
                        last_upper,
                        domain_size,
                        offset,
                        string=last_string,
                        unbounded=True,
                        largest_bucket=False,
                    )
                    vector = csr_matrix(vector)
                    X.append(vector)

                    # Key with empty data_var and bucket_id=-1 for unbounded
                    map_key = (relation.lower(), last_join_attribute.lower(), "", -1, False)
                    map_mcv_to_rows[map_key] = counter
                    map_unconstrained_relation[(relation.lower(), last_join_attribute.lower())] = counter
                    counter += 1

            if X:
                dict_vectors[join_var] = {
                    "X": vstack(X),
                    "map_mcv_to_rows": map_mcv_to_rows,
                    "map_unconstrained_relation": map_unconstrained_relation,
                }

        return dict_vectors

    def svd_decomposition(
        self,
        dict_vectors: Dict,
        k_values: Optional[Dict[str, int]] = None,
    ) -> Dict:
        """
        Apply SVD decomposition to reduce dimensionality (for two-way joins).

        Args:
            dict_vectors: Dictionary from build_vectors_two_way()
            k_values: SVD k values per join variable. If None, uses config defaults.

        Returns:
            Dictionary with X_hat = U @ diag(S) added for each join variable
        """
        if k_values is None:
            k_values = self.config.svd_k_values

        for join_var in tqdm(dict_vectors.keys(), desc="SVD decomposition"):
            X_sparse = csr_matrix(dict_vectors[join_var]["X"])
            k = k_values.get(join_var, 1000)  # Default to 1000 if not specified

            print(f"  {join_var}: computing SVD with k={k}...")
            U, S, V = svds(X_sparse, k=k)

            # X_hat = U @ diag(S)
            X_hat = U @ np.diag(S)

            dict_vectors[join_var]["X_hat"] = X_hat

        return dict_vectors

    def optimize_storage_two_way(self, dict_vectors: Dict) -> Dict:
        """
        Optimize storage for two-way join vectors.

        Removes intermediate data and converts X_hat to float32.

        Args:
            dict_vectors: Dictionary from svd_decomposition()

        Returns:
            Optimized dictionary with reduced memory footprint
        """
        for join_var in tqdm(dict_vectors.keys(), desc="Optimizing storage (two-way)"):
            # Remove original X and vectors
            try:
                del dict_vectors[join_var]["X"]
            except KeyError:
                pass
            try:
                del dict_vectors[join_var]["vectors"]
            except KeyError:
                pass

            # Convert X_hat to float32
            if "X_hat" in dict_vectors[join_var]:
                print(f"Converting {join_var} X_hat to float32")
                dict_vectors[join_var]["X_hat"] = dict_vectors[join_var]["X_hat"].astype(np.float32)

        return dict_vectors

    def run_pipeline_two_way(
        self,
        k_values: Optional[Dict[str, int]] = None,
        output_path: Optional[str] = None,
    ) -> Dict:
        """
        Run the complete two-way join preprocessing pipeline.

        Args:
            k_values: SVD k values per join variable. If None, uses config defaults.
            output_path: Optional path to save the result

        Returns:
            Processed dictionary of degree vectors
        """
        print(f"Building vectors (two-way) for {self.dataset} dataset...")
        vectors = self.build_vectors_two_way()

        print(f"\nPerforming SVD decomposition...")
        reduced = self.svd_decomposition(vectors, k_values=k_values)

        print("\nOptimizing storage...")
        optimized = self.optimize_storage_two_way(reduced)

        if output_path:
            self.save(optimized, output_path)
        elif output_path is None:
            # Generate default output path
            default_path = f"dict_vectors_two_way_join_{self.dataset}.pkl"
            self.save(optimized, default_path)

        return optimized
