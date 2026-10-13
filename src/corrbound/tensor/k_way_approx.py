import pickle
import numpy as np
from scipy.sparse import csr_matrix, hstack

# import corrbound.tensor.db_stats as db
import os

from corrbound.config.paths import CorrBoundPaths
import scipy as sp
import time

# Global variable for dict_vectors - will be loaded dynamically
dict_vectors = None
UPPER_BOUND_FLAG = True

# Integer type of the k-way (k >= 3) products of the cached path, per benchmark.
KWAY_PRODUCT_DTYPES = {"joblight": np.uint32, "stats": np.uint64}


class QueryMatrixCache:
    """
    Cache for matrix slices and index lookups within a single query.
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
        
        cache_key = (relation, join_var, data_var, bucket_mcv_id, is_mcv)

        if cache_key in self.index_cache:
            self.cache_hits += 1
            return self.index_cache[cache_key]

        # Cache miss - compute and store
        self.cache_misses += 1
        join_var_common = db.map_rel_join_col_to_join_var[(relation, join_var)]

        if data_var is not None:
            idx = dict_vectors[join_var_common][(relation, join_var)]["map_mcv_to_rows"][
                (data_var, bucket_mcv_id, is_mcv)
            ]
        else:
            idx = dict_vectors[join_var_common][(relation, join_var)]["map_unconstrained_relation"][
                (relation, join_var)
            ]

        self.index_cache[cache_key] = idx
        return idx

    def get_cached_matrix_slice(self, relation, join_var, data_var, bucket_mcv_id, is_mcv, matrix_type, k_way):
        """Get cached matrix slice - the expensive operation!"""
        
        if os.environ.get("BENCHMARK") == "joblight":
            import corrbound.tensor.db_joblight as db
        elif os.environ.get("BENCHMARK") == "stats":
            import corrbound.tensor.db_stats as db
        else:
            raise ValueError("No benchmark selected")
        
        cache_key = (relation, join_var, data_var, bucket_mcv_id, is_mcv, matrix_type, k_way)

        if cache_key in self.matrix_cache:
            self.cache_hits += 1
            return self.matrix_cache[cache_key]

        # Cache miss - compute and store
        self.cache_misses += 1
        join_var_common = db.map_rel_join_col_to_join_var[(relation, join_var)]
        idx = self.get_cached_index(relation, join_var, data_var, bucket_mcv_id, is_mcv)

        # This is the expensive operation we're caching!
        if matrix_type == "X_hat":
            matrix_slice = dict_vectors[join_var_common][(relation, join_var)]["X_hat"][idx, :].toarray().flatten()
            matrix_slice = matrix_slice.astype(KWAY_PRODUCT_DTYPES[os.environ["BENCHMARK"]])
            
        elif matrix_type == "X_hat_supplement":
            supplement_key = f"X_hat_supplement_{k_way}"
            matrix_slice = dict_vectors[join_var_common][(relation, join_var)][supplement_key][[idx], :]
        else:
            raise ValueError(f"Unknown matrix_type: {matrix_type}")

        self.matrix_cache[cache_key] = matrix_slice
        return matrix_slice

    def get_cache_stats(self):
        """Get cache statistics for debugging"""
        total_requests = self.cache_hits + self.cache_misses
        hit_rate = (self.cache_hits / total_requests * 100) if total_requests > 0 else 0
        return f"hits: {self.cache_hits}, misses: {self.cache_misses}, hit_rate: {hit_rate:.1f}%"


def fast_k_way_multiply_sum(*matrices):
    """
    Optimized k-way sparse matrix multiplication and sum.

    Replaces: X1.multiply(X2).multiply(X3)...multiply(Xk).sum()
    With efficient computation that avoids temporary matrices.

    Now handles uint8 input matrices and converts only sparse data to uint64 internally.
    """
    # For single-row matrices, use direct multiplication of values
    if matrices[0].shape[0] == 1:
        # Convert to dense arrays for single-row case - much faster
        # Convert to uint64 only the actual data, not entire arrays
        # dense_arrays = [mat.toarray().flatten().astype(np.uint64) for mat in matrices]
        dense_arrays = [mat.toarray().flatten() for mat in matrices]
        result = dense_arrays[0]
        for i in range(1, len(dense_arrays)):
            result = result * dense_arrays[i]
        return result.sum()

    # For multi-row sparse matrices, use optimized sparse data multiplication
    # Convert only the sparse data arrays to uint64, not the entire matrices
    first_mat = matrices[0]
    result_data = first_mat.data.astype(np.uint64)  # Convert only sparse data
    result_indices = first_mat.indices.copy()
    result_indptr = first_mat.indptr.copy()

    # Multiply with each subsequent matrix
    for mat in matrices[1:]:
        # Convert result to matrix, multiply, and extract data
        temp_result = csr_matrix((result_data, result_indices, result_indptr), shape=first_mat.shape)
        # Multiply with original matrix (will auto-promote to uint64 due to result_data)
        temp_result = temp_result.multiply(mat)
        result_data = temp_result.data
        result_indices = temp_result.indices
        result_indptr = temp_result.indptr

    return result_data.sum()


def fast_3_way_multiply_sum(v_1, v_2, v_3):
    """
    Optimized k-way sparse matrix multiplication and sum.
    
    Replaces: X1.multiply(X2).multiply(X3)...multiply(Xk).sum()
    With efficient computation that avoids temporary matrices.
    
    Now handles uint8 input matrices and converts only sparse data to uint64 internally.
    """
    
    result = v_1 * v_2 * v_3
    return result.sum()
    
def fast_4_way_multiply_sum(v_1, v_2, v_3, v_4):

    result = v_1 * v_2 * v_3 * v_4
    return result.sum()

def fast_5_way_multiply_sum(v_1, v_2, v_3, v_4, v_5):
    
    result = v_1 * v_2 * v_3 * v_4 * v_5
    return result.sum()

def load_dict_vectors(benchmark: str, R: str):
    """Load dict_vectors pickle file dynamically based on benchmark and R value."""
    global dict_vectors
    file_path = CorrBoundPaths.OUTPUT_DIR / "tensor_objs" / f"dict_vectors_k_way_join_{benchmark}_{R}.pkl"
    dict_vectors = pickle.load(open(file_path, "rb"))


def estimate_3_way_inner_product(
    relation_1,
    relation_2,
    relation_3,
    join_var_1,
    join_var_2,
    join_var_3,
    bucket_mcv_id_1,
    bucket_mcv_id_2,
    bucket_mcv_id_3,
    data_var_1,
    data_var_2,
    data_var_3,
    is_mcv_1,
    is_mcv_2,
    is_mcv_3,
    upper_bound=UPPER_BOUND_FLAG,
):

    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
    elif os.environ.get("BENCHMARK") == "stats":
        import corrbound.tensor.db_stats as db
    else:
        raise ValueError("No benchmark selected")
    
    join_var_1_common = db.map_rel_join_col_to_join_var[(relation_1, join_var_1)]
    join_var_2_common = db.map_rel_join_col_to_join_var[(relation_2, join_var_2)]
    join_var_3_common = db.map_rel_join_col_to_join_var[(relation_3, join_var_3)]

    if data_var_1 is not None:
        idx_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["map_mcv_to_rows"][
            (data_var_1, bucket_mcv_id_1, is_mcv_1)
        ]
    else:
        idx_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["map_unconstrained_relation"][
            (relation_1, join_var_1)
        ]

    if data_var_2 is not None:
        idx_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["map_mcv_to_rows"][
            (data_var_2, bucket_mcv_id_2, is_mcv_2)
        ]
    else:
        idx_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["map_unconstrained_relation"][
            (relation_2, join_var_2)
        ]

    if data_var_3 is not None:
        idx_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["map_mcv_to_rows"][
            (data_var_3, bucket_mcv_id_3, is_mcv_3)
        ]
    else:
        idx_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["map_unconstrained_relation"][
            (relation_3, join_var_3)
        ]

    start_time = time.time()
    X_hat_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["X_hat"][idx_1, :]
    X_hat_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["X_hat"][idx_2, :]
    X_hat_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["X_hat"][idx_3, :]

    # if upper_bound:
    X_1_addition = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["X_hat_supplement_3"][[idx_1], :]
    X_2_addition = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["X_hat_supplement_3"][[idx_2], :]
    X_3_addition = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["X_hat_supplement_3"][[idx_3], :]

    # X_hat_1 = hstack([X_hat_1, X_1_addition])
    # X_hat_2 = hstack([X_hat_2, X_2_addition])
    # X_hat_3 = hstack([X_hat_3, X_3_addition])

    # out_1 = X_hat_1.multiply(X_hat_2).multiply(X_hat_3).sum()
    out_1 = fast_3_way_multiply_sum(X_hat_1, X_hat_2, X_hat_3)
    out_2 = X_1_addition[0, 0] * X_2_addition[0, 0] * X_3_addition[0, 0]
    runtime = time.time() - start_time
    return out_1 + out_2, runtime, idx_1, idx_2, idx_3


def estimate_4_way_inner_product(
    relation_1,
    relation_2,
    relation_3,
    relation_4,
    join_var_1,
    join_var_2,
    join_var_3,
    join_var_4,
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
    upper_bound=UPPER_BOUND_FLAG,
):

    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
    elif os.environ.get("BENCHMARK") == "stats":
        import corrbound.tensor.db_stats as db
    else:
        raise ValueError("No benchmark selected")
    
    join_var_1_common = db.map_rel_join_col_to_join_var[(relation_1, join_var_1)]
    join_var_2_common = db.map_rel_join_col_to_join_var[(relation_2, join_var_2)]
    join_var_3_common = db.map_rel_join_col_to_join_var[(relation_3, join_var_3)]
    join_var_4_common = db.map_rel_join_col_to_join_var[(relation_4, join_var_4)]

    if data_var_1 is not None:
        idx_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["map_mcv_to_rows"][
            (data_var_1, bucket_mcv_id_1, is_mcv_1)
        ]
    else:
        idx_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["map_unconstrained_relation"][
            (relation_1, join_var_1)
        ]

    if data_var_2 is not None:
        idx_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["map_mcv_to_rows"][
            (data_var_2, bucket_mcv_id_2, is_mcv_2)
        ]
    else:
        idx_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["map_unconstrained_relation"][
            (relation_2, join_var_2)
        ]

    if data_var_3 is not None:
        idx_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["map_mcv_to_rows"][
            (data_var_3, bucket_mcv_id_3, is_mcv_3)
        ]
    else:
        idx_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["map_unconstrained_relation"][
            (relation_3, join_var_3)
        ]

    if data_var_4 is not None:
        idx_4 = dict_vectors[join_var_4_common][(relation_4, join_var_4)]["map_mcv_to_rows"][
            (data_var_4, bucket_mcv_id_4, is_mcv_4)
        ]
    else:
        idx_4 = dict_vectors[join_var_4_common][(relation_4, join_var_4)]["map_unconstrained_relation"][
            (relation_4, join_var_4)
        ]

    start_time = time.time()
    X_hat_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["X_hat"][idx_1, :]
    X_hat_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["X_hat"][idx_2, :]
    X_hat_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["X_hat"][idx_3, :]
    X_hat_4 = dict_vectors[join_var_4_common][(relation_4, join_var_4)]["X_hat"][idx_4, :]

    # if upper_bound:
    X_1_addition = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["X_hat_supplement_4"][[idx_1], :]
    X_2_addition = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["X_hat_supplement_4"][[idx_2], :]
    X_3_addition = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["X_hat_supplement_4"][[idx_3], :]
    X_4_addition = dict_vectors[join_var_4_common][(relation_4, join_var_4)]["X_hat_supplement_4"][[idx_4], :]

    # X_hat_1 = hstack([X_hat_1, X_1_addition])
    # X_hat_2 = hstack([X_hat_2, X_2_addition])
    # X_hat_3 = hstack([X_hat_3, X_3_addition])
    # X_hat_4 = hstack([X_hat_4, X_4_addition])
    out_1 = fast_4_way_multiply_sum(X_hat_1, X_hat_2, X_hat_3, X_hat_4)
    # out_1 = X_hat_1.multiply(X_hat_2).multiply(X_hat_3).multiply(X_hat_4).sum()
    out_2 = X_1_addition[0, 0] * X_2_addition[0, 0] * X_3_addition[0, 0] * X_4_addition[0, 0]
    runtime = time.time() - start_time
    return out_1 + out_2, runtime, idx_1, idx_2, idx_3, idx_4


def estimate_5_way_inner_product(
    relation_1,
    relation_2,
    relation_3,
    relation_4,
    relation_5,
    join_var_1,
    join_var_2,
    join_var_3,
    join_var_4,
    join_var_5,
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
    upper_bound=UPPER_BOUND_FLAG,
):
    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
    elif os.environ.get("BENCHMARK") == "stats":
        import corrbound.tensor.db_stats as db
    else:
        raise ValueError("No benchmark selected")
    
    join_var_1_common = db.map_rel_join_col_to_join_var[(relation_1, join_var_1)]
    join_var_2_common = db.map_rel_join_col_to_join_var[(relation_2, join_var_2)]
    join_var_3_common = db.map_rel_join_col_to_join_var[(relation_3, join_var_3)]
    join_var_4_common = db.map_rel_join_col_to_join_var[(relation_4, join_var_4)]
    join_var_5_common = db.map_rel_join_col_to_join_var[(relation_5, join_var_5)]

    if data_var_1 is not None:
        idx_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["map_mcv_to_rows"][
            (data_var_1, bucket_mcv_id_1, is_mcv_1)
        ]
    else:
        idx_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["map_unconstrained_relation"][
            (relation_1, join_var_1)
        ]

    if data_var_2 is not None:
        idx_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["map_mcv_to_rows"][
            (data_var_2, bucket_mcv_id_2, is_mcv_2)
        ]
    else:
        idx_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["map_unconstrained_relation"][
            (relation_2, join_var_2)
        ]

    if data_var_3 is not None:
        idx_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["map_mcv_to_rows"][
            (data_var_3, bucket_mcv_id_3, is_mcv_3)
        ]
    else:
        idx_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["map_unconstrained_relation"][
            (relation_3, join_var_3)
        ]

    if data_var_4 is not None:
        idx_4 = dict_vectors[join_var_4_common][(relation_4, join_var_4)]["map_mcv_to_rows"][
            (data_var_4, bucket_mcv_id_4, is_mcv_4)
        ]
    else:
        idx_4 = dict_vectors[join_var_4_common][(relation_4, join_var_4)]["map_unconstrained_relation"][
            (relation_4, join_var_4)
        ]

    if data_var_5 is not None:
        idx_5 = dict_vectors[join_var_5_common][(relation_5, join_var_5)]["map_mcv_to_rows"][
            (data_var_5, bucket_mcv_id_5, is_mcv_5)
        ]
    else:
        idx_5 = dict_vectors[join_var_5_common][(relation_5, join_var_5)]["map_unconstrained_relation"][
            (relation_5, join_var_5)
        ]

    start_time = time.time()
    # matrices now stay as uint8, conversion handled in fast_k_way_multiply_sum
    X_hat_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["X_hat"][idx_1, :]
    X_hat_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["X_hat"][idx_2, :]
    X_hat_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["X_hat"][idx_3, :]
    X_hat_4 = dict_vectors[join_var_4_common][(relation_4, join_var_4)]["X_hat"][idx_4, :]
    X_hat_5 = dict_vectors[join_var_5_common][(relation_5, join_var_5)]["X_hat"][idx_5, :]

    # if upper_bound:
    X_1_addition = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["X_hat_supplement_5"][[idx_1], :]
    X_2_addition = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["X_hat_supplement_5"][[idx_2], :]
    X_3_addition = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["X_hat_supplement_5"][[idx_3], :]
    X_4_addition = dict_vectors[join_var_4_common][(relation_4, join_var_4)]["X_hat_supplement_5"][[idx_4], :]
    X_5_addition = dict_vectors[join_var_5_common][(relation_5, join_var_5)]["X_hat_supplement_5"][[idx_5], :]

    # X_hat_1 = hstack([X_hat_1, X_1_addition])
    # X_hat_2 = hstack([X_hat_2, X_2_addition])
    # X_hat_3 = hstack([X_hat_3, X_3_addition])
    # X_hat_4 = hstack([X_hat_4, X_4_addition])
    # X_hat_5 = hstack([X_hat_5, X_5_addition])
    out_1 = fast_5_way_multiply_sum(X_hat_1, X_hat_2, X_hat_3, X_hat_4, X_hat_5)
    # out_1 = X_hat_1.multiply(X_hat_2).multiply(X_hat_3).multiply(X_hat_4).multiply(X_hat_5).sum()
    out_2 = X_1_addition[0, 0] * X_2_addition[0, 0] * X_3_addition[0, 0] * X_4_addition[0, 0] * X_5_addition[0, 0]
    runtime = time.time() - start_time
    return out_1 + out_2, runtime, idx_1, idx_2, idx_3, idx_4, idx_5


def estimate_3_way_inner_product_cached(
    relation_1,
    relation_2,
    relation_3,
    join_var_1,
    join_var_2,
    join_var_3,
    bucket_mcv_id_1,
    bucket_mcv_id_2,
    bucket_mcv_id_3,
    data_var_1,
    data_var_2,
    data_var_3,
    is_mcv_1,
    is_mcv_2,
    is_mcv_3,
    matrix_cache,
    upper_bound=UPPER_BOUND_FLAG,
    debug_timing=False,
):
    """Ultra-optimized 3-way estimate using matrix slice caching"""

    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
    elif os.environ.get("BENCHMARK") == "stats":
        import corrbound.tensor.db_stats as db
    else:
        raise ValueError("No benchmark selected")

    start_time = time.time()
    cache_start = time.time()

    # Get cached matrix slices (expensive operations cached!)
    X_hat_1 = matrix_cache.get_cached_matrix_slice(
        relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1, "X_hat", 3
    )
    X_hat_2 = matrix_cache.get_cached_matrix_slice(
        relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2, "X_hat", 3
    )
    X_hat_3 = matrix_cache.get_cached_matrix_slice(
        relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3, "X_hat", 3
    )

    X_1_addition = matrix_cache.get_cached_matrix_slice(
        relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1, "X_hat_supplement", 3
    )
    X_2_addition = matrix_cache.get_cached_matrix_slice(
        relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2, "X_hat_supplement", 3
    )
    X_3_addition = matrix_cache.get_cached_matrix_slice(
        relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3, "X_hat_supplement", 3
    )

    # Get indices for return value (also cached)
    idx_1 = matrix_cache.get_cached_index(relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1)
    idx_2 = matrix_cache.get_cached_index(relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2)
    idx_3 = matrix_cache.get_cached_index(relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3)

    cache_time = time.time() - cache_start
    compute_start = time.time()

    # Compute result
    out_1 = fast_3_way_multiply_sum(X_hat_1, X_hat_2, X_hat_3)
    out_2 = X_1_addition[0, 0] * X_2_addition[0, 0] * X_3_addition[0, 0]

    compute_time = time.time() - compute_start
    total_runtime = time.time() - start_time

    # Optional: Print timing for debugging
    if debug_timing and total_runtime > 0.001:  # Only print if > 1ms
        print(
            f"  3-way: total={total_runtime*1000:.2f}ms, cache={cache_time*1000:.2f}ms, compute={compute_time*1000:.2f}ms"
        )

    return out_1 + out_2, total_runtime, idx_1, idx_2, idx_3


def estimate_4_way_inner_product_cached(
    relation_1,
    relation_2,
    relation_3,
    relation_4,
    join_var_1,
    join_var_2,
    join_var_3,
    join_var_4,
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
    matrix_cache,
    upper_bound=UPPER_BOUND_FLAG,
):
    """Ultra-optimized 4-way estimate using matrix slice caching"""

    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
    elif os.environ.get("BENCHMARK") == "stats":
        import corrbound.tensor.db_stats as db
    else:
        raise ValueError("No benchmark selected")
    
    start_time = time.time()

    # Get cached matrix slices
    X_hat_1 = matrix_cache.get_cached_matrix_slice(
        relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1, "X_hat", 4
    )
    X_hat_2 = matrix_cache.get_cached_matrix_slice(
        relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2, "X_hat", 4
    )
    X_hat_3 = matrix_cache.get_cached_matrix_slice(
        relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3, "X_hat", 4
    )
    X_hat_4 = matrix_cache.get_cached_matrix_slice(
        relation_4, join_var_4, data_var_4, bucket_mcv_id_4, is_mcv_4, "X_hat", 4
    )

    X_1_addition = matrix_cache.get_cached_matrix_slice(
        relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1, "X_hat_supplement", 4
    )
    X_2_addition = matrix_cache.get_cached_matrix_slice(
        relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2, "X_hat_supplement", 4
    )
    X_3_addition = matrix_cache.get_cached_matrix_slice(
        relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3, "X_hat_supplement", 4
    )
    X_4_addition = matrix_cache.get_cached_matrix_slice(
        relation_4, join_var_4, data_var_4, bucket_mcv_id_4, is_mcv_4, "X_hat_supplement", 4
    )

    # Get indices for return value
    idx_1 = matrix_cache.get_cached_index(relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1)
    idx_2 = matrix_cache.get_cached_index(relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2)
    idx_3 = matrix_cache.get_cached_index(relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3)
    idx_4 = matrix_cache.get_cached_index(relation_4, join_var_4, data_var_4, bucket_mcv_id_4, is_mcv_4)

    # Compute result
    out_1 = fast_4_way_multiply_sum(X_hat_1, X_hat_2, X_hat_3, X_hat_4)
    out_2 = X_1_addition[0, 0] * X_2_addition[0, 0] * X_3_addition[0, 0] * X_4_addition[0, 0]

    runtime = time.time() - start_time
    return out_1 + out_2, runtime, idx_1, idx_2, idx_3, idx_4


def estimate_5_way_inner_product_cached(
    relation_1,
    relation_2,
    relation_3,
    relation_4,
    relation_5,
    join_var_1,
    join_var_2,
    join_var_3,
    join_var_4,
    join_var_5,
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
    matrix_cache,
    upper_bound=UPPER_BOUND_FLAG,
):
    """Ultra-optimized 5-way estimate using matrix slice caching"""

    if os.environ.get("BENCHMARK") == "joblight":
        import corrbound.tensor.db_joblight as db
    elif os.environ.get("BENCHMARK") == "stats":
        import corrbound.tensor.db_stats as db
    else:
        raise ValueError("No benchmark selected")
    
    start_time = time.time()

    # Get cached matrix slices
    X_hat_1 = matrix_cache.get_cached_matrix_slice(
        relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1, "X_hat", 5
    )
    X_hat_2 = matrix_cache.get_cached_matrix_slice(
        relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2, "X_hat", 5
    )
    X_hat_3 = matrix_cache.get_cached_matrix_slice(
        relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3, "X_hat", 5
    )
    X_hat_4 = matrix_cache.get_cached_matrix_slice(
        relation_4, join_var_4, data_var_4, bucket_mcv_id_4, is_mcv_4, "X_hat", 5
    )
    X_hat_5 = matrix_cache.get_cached_matrix_slice(
        relation_5, join_var_5, data_var_5, bucket_mcv_id_5, is_mcv_5, "X_hat", 5
    )

    X_1_addition = matrix_cache.get_cached_matrix_slice(
        relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1, "X_hat_supplement", 5
    )
    X_2_addition = matrix_cache.get_cached_matrix_slice(
        relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2, "X_hat_supplement", 5
    )
    X_3_addition = matrix_cache.get_cached_matrix_slice(
        relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3, "X_hat_supplement", 5
    )
    X_4_addition = matrix_cache.get_cached_matrix_slice(
        relation_4, join_var_4, data_var_4, bucket_mcv_id_4, is_mcv_4, "X_hat_supplement", 5
    )
    X_5_addition = matrix_cache.get_cached_matrix_slice(
        relation_5, join_var_5, data_var_5, bucket_mcv_id_5, is_mcv_5, "X_hat_supplement", 5
    )

    # Get indices for return value
    idx_1 = matrix_cache.get_cached_index(relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1)
    idx_2 = matrix_cache.get_cached_index(relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2)
    idx_3 = matrix_cache.get_cached_index(relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3)
    idx_4 = matrix_cache.get_cached_index(relation_4, join_var_4, data_var_4, bucket_mcv_id_4, is_mcv_4)
    idx_5 = matrix_cache.get_cached_index(relation_5, join_var_5, data_var_5, bucket_mcv_id_5, is_mcv_5)

    # Compute result
    out_1 = fast_5_way_multiply_sum(X_hat_1, X_hat_2, X_hat_3, X_hat_4, X_hat_5)
    out_2 = X_1_addition[0, 0] * X_2_addition[0, 0] * X_3_addition[0, 0] * X_4_addition[0, 0] * X_5_addition[0, 0]

    runtime = time.time() - start_time
    return out_1 + out_2, runtime, idx_1, idx_2, idx_3, idx_4, idx_5
