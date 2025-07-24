"""
Fast two-way approximation using Numba acceleration.
Drop-in replacement for two_way_approx.py with significant performance improvements.
"""

import pickle
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
import corrbound.tensor.db_stats as db
from corrbound.config.paths import CorrBoundPaths
from corrbound.tensor.fast_tensor_ops import fast_estimate_2_way_inner_product

# Global variable for dict_vectors - will be loaded dynamically
dict_vectors_two_way = None

def load_dict_vectors(benchmark: str):
    """Load dict_vectors pickle file dynamically based on benchmark name."""
    global dict_vectors_two_way
    file_path = CorrBoundPaths.OUTPUT_DIR / "tensor_objs" / f"dict_vectors_two_way_join_{benchmark}.pkl"
    dict_vectors_two_way = pickle.load(open(file_path, "rb"))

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
    """
    Fast 2-way inner product estimation.
    Uses Numba-accelerated sparse matrix operations for significant speedup.
    """
    return fast_estimate_2_way_inner_product(
        relation_1,
        relation_2,
        join_var_1,
        join_var_2,
        bucket_mcv_id_1,
        bucket_mcv_id_2,
        data_var_1,
        data_var_2,
        is_mcv_1=is_mcv_1,
        is_mcv_2=is_mcv_2,
        dict_vectors_two_way=dict_vectors_two_way
    ) 