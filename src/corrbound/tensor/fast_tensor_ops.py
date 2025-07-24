"""
Fast tensor operations using Numba acceleration.
This module provides drop-in replacements for the existing tensor estimation functions.
"""

import numpy as np
from numba import jit, types
from scipy.sparse import csr_matrix
import time

# Cache for string operations to avoid repeated lowercasing
_string_cache = {}

# Debug flag for matrix type analysis
DEBUG_MATRIX_TYPES = False

def _cached_lower(s):
    """Cache lowercase conversions to avoid repeated string operations."""
    if s is None:
        return None
    if s not in _string_cache:
        _string_cache[s] = s.lower()
    return _string_cache[s]

@jit(nopython=True, cache=True)
def _fast_sparse_dot_2way(data1, indices1, indptr1, 
                          data2, indices2, indptr2,
                          row_idx1, row_idx2):
    """
    Fast 2-way dot product for sparse matrices using Numba.
    Works directly with CSR matrix internals for maximum speed.
    """
    result = 0.0
    
    # Get row bounds
    start1, end1 = indptr1[row_idx1], indptr1[row_idx1 + 1]
    start2, end2 = indptr2[row_idx2], indptr2[row_idx2 + 1]
    
    # Two-pointer technique for sorted indices
    i, j = start1, start2
    while i < end1 and j < end2:
        col1 = indices1[i]
        col2 = indices2[j]
        
        if col1 == col2:
            result += data1[i] * data2[j]
            i += 1
            j += 1
        elif col1 < col2:
            i += 1
        else:
            j += 1
    
    return result

@jit(nopython=True, cache=True)
def _fast_sparse_multiply_3way(data1, indices1, indptr1,
                               data2, indices2, indptr2,
                               data3, indices3, indptr3,
                               row_idx1, row_idx2, row_idx3):
    """
    Fast 3-way sparse matrix element-wise multiplication using Numba.
    """
    result = 0.0
    
    # Get row bounds for each matrix
    start1, end1 = indptr1[row_idx1], indptr1[row_idx1 + 1]
    start2, end2 = indptr2[row_idx2], indptr2[row_idx2 + 1]
    start3, end3 = indptr3[row_idx3], indptr3[row_idx3 + 1]
    
    # Triple loop with early exit optimization
    for i in range(start1, end1):
        col1 = indices1[i]
        val1 = data1[i]
        
        # Find matching column in second matrix
        for j in range(start2, end2):
            col2 = indices2[j]
            if col2 == col1:
                val2 = data2[j]
                
                # Find matching column in third matrix
                for k in range(start3, end3):
                    col3 = indices3[k]
                    if col3 == col1:
                        val3 = data3[k]
                        result += val1 * val2 * val3
                        break
                    elif col3 > col1:
                        break
                break
            elif col2 > col1:
                break
    
    return result

@jit(nopython=True, cache=True)
def _fast_sparse_multiply_4way(data1, indices1, indptr1,
                               data2, indices2, indptr2,
                               data3, indices3, indptr3,
                               data4, indices4, indptr4,
                               row_idx1, row_idx2, row_idx3, row_idx4):
    """
    Fast 4-way sparse matrix element-wise multiplication using Numba.
    """
    result = 0.0
    
    start1, end1 = indptr1[row_idx1], indptr1[row_idx1 + 1]
    start2, end2 = indptr2[row_idx2], indptr2[row_idx2 + 1]
    start3, end3 = indptr3[row_idx3], indptr3[row_idx3 + 1]
    start4, end4 = indptr4[row_idx4], indptr4[row_idx4 + 1]
    
    for i in range(start1, end1):
        col1 = indices1[i]
        val1 = data1[i]
        
        for j in range(start2, end2):
            col2 = indices2[j]
            if col2 == col1:
                val2 = data2[j]
                
                for k in range(start3, end3):
                    col3 = indices3[k]
                    if col3 == col1:
                        val3 = data3[k]
                        
                        for l in range(start4, end4):
                            col4 = indices4[l]
                            if col4 == col1:
                                val4 = data4[l]
                                result += val1 * val2 * val3 * val4
                                break
                            elif col4 > col1:
                                break
                        break
                    elif col3 > col1:
                        break
                break
            elif col2 > col1:
                break
    
    return result

@jit(nopython=True, cache=True)
def _fast_sparse_multiply_5way(data1, indices1, indptr1,
                               data2, indices2, indptr2,
                               data3, indices3, indptr3,
                               data4, indices4, indptr4,
                               data5, indices5, indptr5,
                               row_idx1, row_idx2, row_idx3, row_idx4, row_idx5):
    """
    Fast 5-way sparse matrix element-wise multiplication using Numba.
    """
    result = 0.0
    
    start1, end1 = indptr1[row_idx1], indptr1[row_idx1 + 1]
    start2, end2 = indptr2[row_idx2], indptr2[row_idx2 + 1]
    start3, end3 = indptr3[row_idx3], indptr3[row_idx3 + 1]
    start4, end4 = indptr4[row_idx4], indptr4[row_idx4 + 1]
    start5, end5 = indptr5[row_idx5], indptr5[row_idx5 + 1]
    
    for i in range(start1, end1):
        col1 = indices1[i]
        val1 = data1[i]
        
        for j in range(start2, end2):
            col2 = indices2[j]
            if col2 == col1:
                val2 = data2[j]
                
                for k in range(start3, end3):
                    col3 = indices3[k]
                    if col3 == col1:
                        val3 = data3[k]
                        
                        for l in range(start4, end4):
                            col4 = indices4[l]
                            if col4 == col1:
                                val4 = data4[l]
                                
                                for m in range(start5, end5):
                                    col5 = indices5[m]
                                    if col5 == col1:
                                        val5 = data5[m]
                                        result += val1 * val2 * val3 * val4 * val5
                                        break
                                    elif col5 > col1:
                                        break
                                break
                            elif col4 > col1:
                                break
                        break
                    elif col3 > col1:
                        break
                break
            elif col2 > col1:
                break
    
    return result

def _ensure_csr_format(matrix):
    """Ensure matrix is in CSR format for optimal performance."""
    import numpy as np
    from scipy.sparse import csr_matrix, issparse
    
    # If already sparse, convert to CSR
    if issparse(matrix):
        return matrix.tocsr()
    
    # If dense numpy array, convert to sparse CSR
    elif isinstance(matrix, np.ndarray):
        return csr_matrix(matrix)
    
    # If has tocsr method (other sparse types), use it
    elif hasattr(matrix, 'tocsr'):
        return matrix.tocsr()
    
    # Fallback: try to convert to numpy array then sparse
    else:
        try:
            return csr_matrix(np.array(matrix))
        except Exception as e:
            raise ValueError(f"Cannot convert matrix to CSR format: {type(matrix)}, error: {e}")

def _is_sparse_matrix(matrix):
    """Check if matrix is in sparse format with CSR attributes."""
    return (hasattr(matrix, 'data') and 
            hasattr(matrix, 'indices') and 
            hasattr(matrix, 'indptr'))

def _safe_get_sparse_attributes(matrix):
    """Safely get sparse matrix attributes, converting if necessary."""
    global DEBUG_MATRIX_TYPES
    
    if DEBUG_MATRIX_TYPES:
        print(f"Processing matrix type: {type(matrix)}, Shape: {getattr(matrix, 'shape', 'unknown')}")
        from scipy.sparse import issparse
        print(f"Is sparse: {issparse(matrix)}")
    
    try:
        # Ensure matrix is in CSR format
        csr_matrix = _ensure_csr_format(matrix)
        return csr_matrix.data, csr_matrix.indices, csr_matrix.indptr
    except Exception as e:
        print(f"Warning: Failed to convert matrix to sparse format: {e}")
        print(f"Matrix type: {type(matrix)}, Shape: {getattr(matrix, 'shape', 'unknown')}")
        # Fallback: create a minimal sparse representation
        import numpy as np
        from scipy.sparse import csr_matrix
        
        if hasattr(matrix, 'shape'):
            # Convert to sparse even if inefficient
            sparse_mat = csr_matrix(np.array(matrix))
            return sparse_mat.data, sparse_mat.indices, sparse_mat.indptr
        else:
            raise ValueError(f"Cannot handle matrix type {type(matrix)}: {e}")

def _fallback_to_original_computation(X_hat_1, X_hat_2, idx_1, idx_2):
    """Fallback to original computation method when Numba fails."""
    import numpy as np
    try:
        # Extract rows and compute dot product using original method
        if hasattr(X_hat_1, 'getrow'):
            row1 = X_hat_1.getrow(idx_1).toarray().flatten()
            row2 = X_hat_2.getrow(idx_2).toarray().flatten()
        else:
            row1 = X_hat_1[idx_1, :] if X_hat_1.ndim > 1 else X_hat_1
            row2 = X_hat_2[idx_2, :] if X_hat_2.ndim > 1 else X_hat_2
            
        return np.dot(row1, row2)
    except Exception as e:
        print(f"Fallback computation also failed: {e}")
        return 0.0

def _fallback_3way_computation(X_hat_1, X_hat_2, X_hat_3, idx_1, idx_2, idx_3):
    """Fallback to original 3-way computation method."""
    try:
        # Use original scipy sparse operations
        from scipy.sparse import issparse
        
        if issparse(X_hat_1):
            result = X_hat_1[idx_1, :].multiply(X_hat_2[idx_2, :]).multiply(X_hat_3[idx_3, :]).sum()
        else:
            # Dense computation
            import numpy as np
            row1 = X_hat_1[idx_1, :] if X_hat_1.ndim > 1 else X_hat_1
            row2 = X_hat_2[idx_2, :] if X_hat_2.ndim > 1 else X_hat_2  
            row3 = X_hat_3[idx_3, :] if X_hat_3.ndim > 1 else X_hat_3
            result = np.sum(row1 * row2 * row3)
            
        return float(result)
    except Exception as e:
        print(f"Fallback 3-way computation failed: {e}")
        return 0.0

def fast_estimate_2_way_inner_product(
    relation_1, relation_2, join_var_1, join_var_2,
    bucket_mcv_id_1, bucket_mcv_id_2, data_var_1, data_var_2,
    is_mcv_1=True, is_mcv_2=True, dict_vectors_two_way=None
):
    """
    Fast 2-way inner product estimation using Numba acceleration.
    Drop-in replacement for estimate_2_way_inner_product.
    """
    import corrbound.tensor.db_stats as db
    
    # Use cached lowercase conversions
    relation_1 = _cached_lower(relation_1)
    relation_2 = _cached_lower(relation_2)
    join_var_1 = _cached_lower(join_var_1)
    join_var_2 = _cached_lower(join_var_2)
    data_var_1 = _cached_lower(data_var_1)
    data_var_2 = _cached_lower(data_var_2)
    
    join_var_1_common = db.map_rel_join_col_to_join_var[(relation_1, join_var_1)]
    join_var_2_common = db.map_rel_join_col_to_join_var[(relation_2, join_var_2)]
    
    if join_var_1_common != join_var_2_common:
        raise ValueError("Join variables must be the same")
    
    # Get indices
    if data_var_1 is not None and bucket_mcv_id_1 is not None:
        idx_1 = dict_vectors_two_way[join_var_1_common]["map_mcv_to_rows"][
            (relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1)
        ]
    else:
        idx_1 = dict_vectors_two_way[join_var_1_common]["map_unconstrained_relation"][(relation_1, join_var_1)]
    
    if data_var_2 is not None and bucket_mcv_id_2 is not None:
        idx_2 = dict_vectors_two_way[join_var_2_common]["map_mcv_to_rows"][
            (relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2)
        ]
    else:
        idx_2 = dict_vectors_two_way[join_var_2_common]["map_unconstrained_relation"][(relation_2, join_var_2)]
    
    # Get matrices and ensure CSR format
    X_hat_1 = dict_vectors_two_way[join_var_1_common]["X_hat"]
    X_hat_2 = dict_vectors_two_way[join_var_2_common]["X_hat"]
    
    # Try fast Numba computation first
    try:
        # Get sparse matrix attributes safely
        data1, indices1, indptr1 = _safe_get_sparse_attributes(X_hat_1)
        data2, indices2, indptr2 = _safe_get_sparse_attributes(X_hat_2)
        
        # Use fast Numba computation
        result = _fast_sparse_dot_2way(
            data1, indices1, indptr1,
            data2, indices2, indptr2,
            idx_1, idx_2
        )
    except Exception as e:
        print(f"Fast computation failed, using fallback: {e}")
        result = _fallback_to_original_computation(X_hat_1, X_hat_2, idx_1, idx_2)
    
    return result, idx_1, idx_2

def fast_estimate_3_way_inner_product(
    relation_1, relation_2, relation_3,
    join_var_1, join_var_2, join_var_3,
    bucket_mcv_id_1, bucket_mcv_id_2, bucket_mcv_id_3,
    data_var_1, data_var_2, data_var_3,
    is_mcv_1, is_mcv_2, is_mcv_3, upper_bound=True, dict_vectors=None
):
    """
    Fast 3-way inner product estimation using Numba acceleration.
    Drop-in replacement for estimate_3_way_inner_product.
    """
    import corrbound.tensor.db_stats as db
    
    # Use cached lowercase conversions
    relation_1 = _cached_lower(relation_1)
    relation_2 = _cached_lower(relation_2)
    relation_3 = _cached_lower(relation_3)
    join_var_1 = _cached_lower(join_var_1)
    join_var_2 = _cached_lower(join_var_2)
    join_var_3 = _cached_lower(join_var_3)
    data_var_1 = _cached_lower(data_var_1)
    data_var_2 = _cached_lower(data_var_2)
    data_var_3 = _cached_lower(data_var_3)
    
    join_var_1_common = db.map_rel_join_col_to_join_var[(relation_1, join_var_1)]
    join_var_2_common = db.map_rel_join_col_to_join_var[(relation_2, join_var_2)]
    join_var_3_common = db.map_rel_join_col_to_join_var[(relation_3, join_var_3)]
    
    if join_var_1_common != join_var_2_common or join_var_1_common != join_var_3_common:
        raise ValueError("Join variables must be the same")
    
    # Get indices with optimized lookups
    if data_var_1 is not None and bucket_mcv_id_1 is not None:
        idx_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["map_mcv_to_rows"][
            (data_var_1, bucket_mcv_id_1, is_mcv_1)
        ]
    else:
        idx_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["map_unconstrained_relation"][
            (relation_1, join_var_1)
        ]
    
    if data_var_2 is not None and bucket_mcv_id_2 is not None:
        idx_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["map_mcv_to_rows"][
            (data_var_2, bucket_mcv_id_2, is_mcv_2)
        ]
    else:
        idx_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["map_unconstrained_relation"][
            (relation_2, join_var_2)
        ]
    
    if data_var_3 is not None and bucket_mcv_id_3 is not None:
        idx_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["map_mcv_to_rows"][
            (data_var_3, bucket_mcv_id_3, is_mcv_3)
        ]
    else:
        idx_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["map_unconstrained_relation"][
            (relation_3, join_var_3)
        ]
    
    # Get matrices and prepare for sparse operations
    X_hat_1 = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["X_hat"]
    X_hat_2 = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["X_hat"]
    X_hat_3 = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["X_hat"]
    
    # Try fast Numba computation first
    try:
        # Get sparse matrix attributes safely
        data1, indices1, indptr1 = _safe_get_sparse_attributes(X_hat_1)
        data2, indices2, indptr2 = _safe_get_sparse_attributes(X_hat_2)
        data3, indices3, indptr3 = _safe_get_sparse_attributes(X_hat_3)
        
        # Use fast Numba computation
        out_1 = _fast_sparse_multiply_3way(
            data1, indices1, indptr1,
            data2, indices2, indptr2,
            data3, indices3, indptr3,
            idx_1, idx_2, idx_3
        )
    except Exception as e:
        print(f"Fast 3-way computation failed, using fallback: {e}")
        out_1 = _fallback_3way_computation(X_hat_1, X_hat_2, X_hat_3, idx_1, idx_2, idx_3)
    
    # Add supplement terms
    X_1_addition = dict_vectors[join_var_1_common][(relation_1, join_var_1)]["X_hat_supplement_3"][idx_1, 0]
    X_2_addition = dict_vectors[join_var_2_common][(relation_2, join_var_2)]["X_hat_supplement_3"][idx_2, 0]
    X_3_addition = dict_vectors[join_var_3_common][(relation_3, join_var_3)]["X_hat_supplement_3"][idx_3, 0]
    
    out_2 = X_1_addition * X_2_addition * X_3_addition
    res = out_1 + out_2
    
    return res, idx_1, idx_2, idx_3

def fast_estimate_4_way_inner_product(
    relation_1, relation_2, relation_3, relation_4,
    join_var_1, join_var_2, join_var_3, join_var_4,
    bucket_mcv_id_1, bucket_mcv_id_2, bucket_mcv_id_3, bucket_mcv_id_4,
    data_var_1, data_var_2, data_var_3, data_var_4,
    is_mcv_1, is_mcv_2, is_mcv_3, is_mcv_4, upper_bound=True, dict_vectors=None
):
    """
    Fast 4-way inner product estimation using Numba acceleration.
    Drop-in replacement for estimate_4_way_inner_product.
    """
    import corrbound.tensor.db_stats as db
    
    # Use cached lowercase conversions
    relation_1 = _cached_lower(relation_1)
    relation_2 = _cached_lower(relation_2)
    relation_3 = _cached_lower(relation_3)
    relation_4 = _cached_lower(relation_4)
    join_var_1 = _cached_lower(join_var_1)
    join_var_2 = _cached_lower(join_var_2)
    join_var_3 = _cached_lower(join_var_3)
    join_var_4 = _cached_lower(join_var_4)
    data_var_1 = _cached_lower(data_var_1)
    data_var_2 = _cached_lower(data_var_2)
    data_var_3 = _cached_lower(data_var_3)
    data_var_4 = _cached_lower(data_var_4)
    
    join_var_1_common = db.map_rel_join_col_to_join_var[(relation_1, join_var_1)]
    join_var_2_common = db.map_rel_join_col_to_join_var[(relation_2, join_var_2)]
    join_var_3_common = db.map_rel_join_col_to_join_var[(relation_3, join_var_3)]
    join_var_4_common = db.map_rel_join_col_to_join_var[(relation_4, join_var_4)]
    
    if not (join_var_1_common == join_var_2_common == join_var_3_common == join_var_4_common):
        raise ValueError("Join variables must be the same")
    
    # Get indices (optimized lookup pattern)
    common_var = join_var_1_common
    indices = []
    
    for i, (rel, jv, dv, bid, is_mcv) in enumerate([
        (relation_1, join_var_1, data_var_1, bucket_mcv_id_1, is_mcv_1),
        (relation_2, join_var_2, data_var_2, bucket_mcv_id_2, is_mcv_2),
        (relation_3, join_var_3, data_var_3, bucket_mcv_id_3, is_mcv_3),
        (relation_4, join_var_4, data_var_4, bucket_mcv_id_4, is_mcv_4)
    ]):
        if dv is not None and bid is not None:
            idx = dict_vectors[common_var][(rel, jv)]["map_mcv_to_rows"][(dv, bid, is_mcv)]
        else:
            idx = dict_vectors[common_var][(rel, jv)]["map_unconstrained_relation"][(rel, jv)]
        indices.append(idx)
    
    idx_1, idx_2, idx_3, idx_4 = indices
    
    # Get matrices and prepare for sparse operations
    X_hat_1 = dict_vectors[common_var][(relation_1, join_var_1)]["X_hat"]
    X_hat_2 = dict_vectors[common_var][(relation_2, join_var_2)]["X_hat"]
    X_hat_3 = dict_vectors[common_var][(relation_3, join_var_3)]["X_hat"]
    X_hat_4 = dict_vectors[common_var][(relation_4, join_var_4)]["X_hat"]
    
    # Try fast Numba computation first
    try:
        # Get sparse matrix attributes safely
        data1, indices1, indptr1 = _safe_get_sparse_attributes(X_hat_1)
        data2, indices2, indptr2 = _safe_get_sparse_attributes(X_hat_2)
        data3, indices3, indptr3 = _safe_get_sparse_attributes(X_hat_3)
        data4, indices4, indptr4 = _safe_get_sparse_attributes(X_hat_4)
        
        # Use fast Numba computation
        out_1 = _fast_sparse_multiply_4way(
            data1, indices1, indptr1,
            data2, indices2, indptr2,
            data3, indices3, indptr3,
            data4, indices4, indptr4,
            idx_1, idx_2, idx_3, idx_4
        )
    except Exception as e:
        print(f"Fast 4-way computation failed, using fallback: {e}")
        # Fallback to original scipy operations
        try:
            from scipy.sparse import issparse
            if issparse(X_hat_1):
                out_1 = (X_hat_1[idx_1, :].multiply(X_hat_2[idx_2, :])
                        .multiply(X_hat_3[idx_3, :]).multiply(X_hat_4[idx_4, :]).sum())
            else:
                import numpy as np
                rows = [X_hat_1[idx_1, :], X_hat_2[idx_2, :], X_hat_3[idx_3, :], X_hat_4[idx_4, :]]
                out_1 = np.sum(np.prod(rows, axis=0))
            out_1 = float(out_1)
        except Exception:
            out_1 = 0.0
    
    # Add supplement terms
    X_1_addition = dict_vectors[common_var][(relation_1, join_var_1)]["X_hat_supplement_4"][idx_1, 0]
    X_2_addition = dict_vectors[common_var][(relation_2, join_var_2)]["X_hat_supplement_4"][idx_2, 0]
    X_3_addition = dict_vectors[common_var][(relation_3, join_var_3)]["X_hat_supplement_4"][idx_3, 0]
    X_4_addition = dict_vectors[common_var][(relation_4, join_var_4)]["X_hat_supplement_4"][idx_4, 0]
    
    out_2 = X_1_addition * X_2_addition * X_3_addition * X_4_addition
    res = out_1 + out_2
    
    return res, idx_1, idx_2, idx_3, idx_4

def fast_estimate_5_way_inner_product(
    relation_1, relation_2, relation_3, relation_4, relation_5,
    join_var_1, join_var_2, join_var_3, join_var_4, join_var_5,
    bucket_mcv_id_1, bucket_mcv_id_2, bucket_mcv_id_3, bucket_mcv_id_4, bucket_mcv_id_5,
    data_var_1, data_var_2, data_var_3, data_var_4, data_var_5,
    is_mcv_1, is_mcv_2, is_mcv_3, is_mcv_4, is_mcv_5, upper_bound=True, dict_vectors=None
):
    """
    Fast 5-way inner product estimation using Numba acceleration.
    Drop-in replacement for estimate_5_way_inner_product.
    """
    import corrbound.tensor.db_stats as db
    
    # Use cached lowercase conversions
    relations = [_cached_lower(r) for r in [relation_1, relation_2, relation_3, relation_4, relation_5]]
    join_vars = [_cached_lower(jv) for jv in [join_var_1, join_var_2, join_var_3, join_var_4, join_var_5]]
    data_vars = [_cached_lower(dv) for dv in [data_var_1, data_var_2, data_var_3, data_var_4, data_var_5]]
    
    # Get common join variable
    common_vars = [db.map_rel_join_col_to_join_var[(relations[i], join_vars[i])] for i in range(5)]
    if not all(cv == common_vars[0] for cv in common_vars):
        raise ValueError("Join variables must be the same")
    
    common_var = common_vars[0]
    
    # Get indices (batch processing for efficiency)
    indices = []
    bucket_ids = [bucket_mcv_id_1, bucket_mcv_id_2, bucket_mcv_id_3, bucket_mcv_id_4, bucket_mcv_id_5]
    is_mcvs = [is_mcv_1, is_mcv_2, is_mcv_3, is_mcv_4, is_mcv_5]
    
    for i in range(5):
        if data_vars[i] is not None and bucket_ids[i] is not None:
            idx = dict_vectors[common_var][(relations[i], join_vars[i])]["map_mcv_to_rows"][
                (data_vars[i], bucket_ids[i], is_mcvs[i])
            ]
        else:
            idx = dict_vectors[common_var][(relations[i], join_vars[i])]["map_unconstrained_relation"][
                (relations[i], join_vars[i])
            ]
        indices.append(idx)
    
    # Get matrices and prepare for sparse operations
    matrices = []
    sparse_attrs = []
    for i in range(5):
        matrix = dict_vectors[common_var][(relations[i], join_vars[i])]["X_hat"]
        matrices.append(matrix)
        data, indices_arr, indptr = _safe_get_sparse_attributes(matrix)
        sparse_attrs.append((data, indices_arr, indptr))
    
    # Try fast Numba computation first
    try:
        # Use fast Numba computation
        out_1 = _fast_sparse_multiply_5way(
            sparse_attrs[0][0], sparse_attrs[0][1], sparse_attrs[0][2],
            sparse_attrs[1][0], sparse_attrs[1][1], sparse_attrs[1][2],
            sparse_attrs[2][0], sparse_attrs[2][1], sparse_attrs[2][2],
            sparse_attrs[3][0], sparse_attrs[3][1], sparse_attrs[3][2],
            sparse_attrs[4][0], sparse_attrs[4][1], sparse_attrs[4][2],
            indices[0], indices[1], indices[2], indices[3], indices[4]
        )
    except Exception as e:
        print(f"Fast 5-way computation failed, using fallback: {e}")
        # Fallback to original scipy operations
        try:
            from scipy.sparse import issparse
            if issparse(matrices[0]):
                result = matrices[0][indices[0], :]
                for i in range(1, 5):
                    result = result.multiply(matrices[i][indices[i], :])
                out_1 = result.sum()
            else:
                import numpy as np
                rows = [matrices[i][indices[i], :] for i in range(5)]
                out_1 = np.sum(np.prod(rows, axis=0))
            out_1 = float(out_1)
        except Exception:
            out_1 = 0.0
    
    # Add supplement terms
    supplements = []
    for i in range(5):
        supplement = dict_vectors[common_var][(relations[i], join_vars[i])]["X_hat_supplement_5"][indices[i], 0]
        supplements.append(supplement)
    
    out_2 = supplements[0] * supplements[1] * supplements[2] * supplements[3] * supplements[4]
    res = out_1 + out_2
    
    return res, indices[0], indices[1], indices[2], indices[3], indices[4] 