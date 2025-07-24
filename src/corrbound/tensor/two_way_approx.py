import pickle
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from typing import Dict, Any, Optional

import os
try:
    if os.environ.get("BENCHMARK") is not None:
        raise ValueError("No benchmark selected")
    else:
        if os.environ.get("BENCHMARK") == "joblight":
            import corrbound.tensor.db_joblight as db
        else:
            import corrbound.tensor.db_stats as db
except:
    raise ValueError("No benchmark selected")
from corrbound.config.paths import CorrBoundPaths
import time

# Global variable for dict_vectors - will be loaded dynamically
dict_vectors_two_way: Optional[Dict[str, Any]] = None


class TwoWayQueryMatrixCache:
    """
    Cache for 2-way join matrix slices and index lookups within a single query.
    Ensures experimental isolation - each query gets a fresh cache.
    """

    def __init__(self):
        self.index_cache = {}  # Cache for index lookups
        self.matrix_cache = {}  # Cache for matrix slices
        self.cache_hits = 0
        self.cache_misses = 0

    def get_cached_index(self, relation, join_var, data_var, bucket_mcv_id, is_mcv):
        """Get cached index lookup result"""
        if os.environ.get("BENCHMARK") == "joblight":
            import corrbound.tensor.db_joblight as db
        elif os.environ.get("BENCHMARK") == "stats":
            import corrbound.tensor.db_stats as db
        else:
            raise ValueError("No benchmark selected")
        
        if dict_vectors_two_way is None:
            raise RuntimeError("dict_vectors_two_way not loaded. Call load_dict_vectors() first.")

        cache_key = (relation, join_var, data_var, bucket_mcv_id, is_mcv)

        if cache_key in self.index_cache:
            self.cache_hits += 1
            return self.index_cache[cache_key]

        # Cache miss - compute and store
        self.cache_misses += 1
        join_var_common = db.map_rel_join_col_to_join_var[(relation, join_var)]

        if data_var is not None:
            idx = dict_vectors_two_way[join_var_common]["map_mcv_to_rows"][
                (relation, join_var, data_var, bucket_mcv_id, is_mcv)
            ]
        else:
            idx = dict_vectors_two_way[join_var_common]["map_unconstrained_relation"][(relation, join_var)]

        self.index_cache[cache_key] = idx
        return idx

    def get_cached_matrix_slice(self, relation, join_var, data_var, bucket_mcv_id, is_mcv, matrix_type="X_hat"):
        """Get cached matrix slice - the expensive operation!"""
        
        if os.environ.get("BENCHMARK") == "joblight":
            import corrbound.tensor.db_joblight as db
        elif os.environ.get("BENCHMARK") == "stats":
            import corrbound.tensor.db_stats as db
        else:
            raise ValueError("No benchmark selected")
        
        if dict_vectors_two_way is None:
            raise RuntimeError("dict_vectors_two_way not loaded. Call load_dict_vectors() first.")

        cache_key = (relation, join_var, data_var, bucket_mcv_id, is_mcv, matrix_type)

        if cache_key in self.matrix_cache:
            self.cache_hits += 1
            return self.matrix_cache[cache_key]

        # Cache miss - compute and store
        self.cache_misses += 1
        join_var_common = db.map_rel_join_col_to_join_var[(relation, join_var)]
        idx = self.get_cached_index(relation, join_var, data_var, bucket_mcv_id, is_mcv)

        # This is the expensive operation we're caching!
        matrix_slice = dict_vectors_two_way[join_var_common][matrix_type][idx]

        self.matrix_cache[cache_key] = matrix_slice
        return matrix_slice

    def get_cache_stats(self):
        """Get cache statistics for debugging"""
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_requests * 100) if total_requests > 0 else 0
        return f"hits: {self.cache_hits}, misses: {self.cache_misses}, hit_rate: {hit_rate:.1f}%"


def load_dict_vectors(benchmark: str):
    """Load dict_vectors pickle file dynamically based on benchmark name."""
    global dict_vectors_two_way
    file_path = CorrBoundPaths.OUTPUT_DIR / "tensor_objs" / f"dict_vectors_two_way_join_{benchmark}.pkl"
    dict_vectors_two_way = pickle.load(open(file_path, "rb"))


def fast_dot_product(matrix1, idx1, matrix2, idx2):
    """
    Optimized dot product for dense matrices.

    Replaces: np.dot(matrix1[idx1, :], matrix2[idx2, :])
    With potentially more efficient computation.
    """
    # For dense matrices, np.dot is already heavily optimized
    # The main optimization is to reduce function call overhead
    # and handle special cases

    if matrix1 is matrix2 and idx1 == idx2:
        # Same matrix, same row - compute squared norm
        row = matrix1[idx1]
        return np.sum(row * row)

    # Use einsum for potentially better memory access patterns
    # For large vectors, this can be faster than np.dot
    return np.einsum("i,i", matrix1[idx1], matrix2[idx2])


def estimate_2_way_inner_product(
    relation_1,
    relation_2,
    join_var_1,
    join_var_2,
    bucket_mcv_id_1,
    bucket_mcv_id_2,
    data_var_1,
    data_var_2,
    is_mcv_1=True,
    is_mcv_2=True,
):
    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
    elif os.environ.get("BENCHMARK") == "stats":
        import corrbound.tensor.db_stats as db
    else:
        raise ValueError("No benchmark selected")
    
    if dict_vectors_two_way is None:
        raise RuntimeError("dict_vectors_two_way not loaded. Call load_dict_vectors() first.")

    join_var_1_common = db.map_rel_join_col_to_join_var[(relation_1, join_var_1)]
    join_var_2_common = db.map_rel_join_col_to_join_var[(relation_2, join_var_2)]

    if data_var_1 is not None:
        idx_1 = dict_vectors_two_way[join_var_1_common]["map_mcv_to_rows"][
            (relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1)
        ]
    else:
        idx_1 = dict_vectors_two_way[join_var_1_common]["map_unconstrained_relation"][(relation_1, join_var_1)]

    if data_var_2 is not None:
        idx_2 = dict_vectors_two_way[join_var_2_common]["map_mcv_to_rows"][
            (relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2)
        ]
    else:
        idx_2 = dict_vectors_two_way[join_var_2_common]["map_unconstrained_relation"][(relation_2, join_var_2)]

    start_time = time.time()
    # out = fast_dot_product(dict_vectors_two_way[join_var_1_common]["X_hat"], idx_1,
    #                     dict_vectors_two_way[join_var_2_common]["X_hat"], idx_2)
    out = np.dot(
        dict_vectors_two_way[join_var_1_common]["X_hat"][idx_1], dict_vectors_two_way[join_var_2_common]["X_hat"][idx_2]
    )

    runtime = time.time() - start_time
    return out, runtime, idx_1, idx_2


def estimate_2_way_inner_product_cached(
    relation_1,
    relation_2,
    join_var_1,
    join_var_2,
    bucket_mcv_id_1,
    bucket_mcv_id_2,
    data_var_1,
    data_var_2,
    matrix_cache,
    is_mcv_1=True,
    is_mcv_2=True,
    debug_timing=False,
):
    """
    Ultra-optimized 2-way estimate using matrix slice caching.
    This caches the expensive dict_vectors_two_way[...]["X_hat"][idx] operations.
    """
    start_time = time.time()
    cache_start = time.time()

    # Get cached matrix slices (expensive operations cached!)
    X_hat_1 = matrix_cache.get_cached_matrix_slice(
        relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1, "X_hat"
    )
    X_hat_2 = matrix_cache.get_cached_matrix_slice(
        relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2, "X_hat"
    )

    # Get indices for return value (also cached)
    idx_1 = matrix_cache.get_cached_index(relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1)
    idx_2 = matrix_cache.get_cached_index(relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2)

    cache_time = time.time() - cache_start
    compute_start = time.time()

    # Compute result using cached matrix slices
    out = np.dot(X_hat_1, X_hat_2)

    compute_time = time.time() - compute_start
    total_runtime = time.time() - start_time

    # Optional: Print timing for debugging
    if debug_timing and total_runtime > 0.001:  # Only print if > 1ms
        print(
            f"  2-way: total={total_runtime*1000:.2f}ms, cache={cache_time*1000:.2f}ms, compute={compute_time*1000:.2f}ms"
        )

    return out, total_runtime, idx_1, idx_2
