"""2-way degree-vector embeddings (CorrBound-d/-e preprocessing for 2-way joins).

Per join variable, all degree vectors of all (relation, join attribute, MCV/bucket) are stacked
into X; the rank-k eigendecomposition of X X^T (= squared singular values of X) gives
X_hat = U sqrt(S) with X_hat X_hat^T ~= X X^T, stored as float32.

Output: ``<output_dir>/dict_vectors_two_way_join_<benchmark>.pkl``.

Algorithm unchanged from the original code (rank-k eigendecomposition of X X^T). Changes: explicit
paths, read-only DB connection, configurable rank ``k`` (JOBlight 1000, STATS users_id 1000 /
posts_id 1500, = preprocessing/config.py svd_k_values), a fixed ARPACK start
vector (``random_state``), timing return values and an atomic pickle write, plus:
  * ``two_way_vectors_from_kway``: the 2-way vectors are the k-way degree vectors in another row
    order, so they are taken from the k-way build instead of querying the database again
    (identical X and row maps, checked on JOBlight and STATS);
  * ``solver="dense"``: exact integer Gram matrix X X^T (row blocks in parallel threads) and
    LAPACK dsyevd, top-k eigenpairs kept; identical rows of X are merged first (exact
    reformulation, smaller matrix). Same decomposition as ARPACK/dsyevr up to eigenvector signs
    and solver tolerance (estimates of the accuracy experiment: max |log2 diff| 1.7e-7).
"""

import duckdb
import os
from corrbound.config.paths import CorrBoundPaths

DATA_DIR = CorrBoundPaths.DATA_DIR
OUTPUT_DIR = CorrBoundPaths.OUTPUT_DIR

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import svds
import time

from corrbound.tensor.data_preparation import JOIN_VARS, atomic_pickle_dump, default_paths, get_db_module

# fallback rank of the 2-way embedding
DEFAULT_SVD_K = 1500


def contains_colons(string):
    try:
        if ":" in str(string):
            return True
    except:
        return False


def build_two_way_vectors(benchmark: str, db_path=None, mcv_directory=None, verbose=True):
    db = get_db_module(benchmark)
    d_db, d_mcv = default_paths(benchmark)
    db_path = str(db_path or d_db)
    mcv_directory = str(mcv_directory or d_mcv)

    con = duckdb.connect(db_path, read_only=True)

    mcv_hist_files = os.listdir(mcv_directory)

    mcv_hist_files = [f for f in mcv_hist_files if f.endswith(".csv")]
    files_mcv = [f for f in mcv_hist_files if "mcv" in f]
    if verbose:
        print(files_mcv)
    files_hist = [f for f in mcv_hist_files if "histogram" in f]

    join_vars = JOIN_VARS[benchmark]

    dict_vectors = {}

    for join_var in join_vars:
        X  = []
        map_mcv_to_rows = {}
        map_unconstrained_relation = {}
        relations = list(db.join_variables[join_var].keys())
        counter = 0
        domain_size_join_variable = db.domain_sizes_join_variables[join_var][2]
        offset_domain_size_join_variable = db.shift_domain_variables[join_var]

        for relation in db.relations_data_vars.keys():
            if relation.lower() not in db.join_variables[join_var].keys():
                continue
            data_vars = db.relations_data_vars[relation]
            for data_var in data_vars:
                file_name = f"{mcv_directory}/{benchmark}_{relation}_{data_var}.csv"
                data_var = data_var.replace("_mcv", "").replace("_histogram", "")

                join_attributes = db.join_variables[join_var][relation.lower()]

                if verbose:
                    print("Processing file: ", file_name)
                for join_attribute in join_attributes:

                    if file_name.split("/")[-1] in files_mcv:
                        df = pd.read_csv(file_name)
                        for index, row in df.iterrows():
                            bucket_mcv_id = row["mcv_id"]
                            value = row["value"]
                            vector = db.get_degree_vector_relation_mcv(
                                con,
                                relation,
                                join_attribute,
                                data_var,
                                value,
                                domain_size_join_variable,
                                offset_domain_size_join_variable
                                )
                            vector = csr_matrix(vector)
                            X.append(vector)
                            map_mcv_to_rows[(relation.lower(), join_attribute.lower(), data_var.lower(), int(bucket_mcv_id), True)] = counter
                            if np.isnan(value):
                                map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter
                            counter += 1

                    else:
                        df = pd.read_csv(file_name)
                        for index, row in df.iterrows():
                            bucket_mcv_id = row["bucket_id"]
                            lower = row["lower_bound"]
                            upper = row["upper_bound"]
                            string = contains_colons(lower) or contains_colons(upper)

                            if pd.isna(lower) and pd.isna(upper):
                                unbounded = True
                            else:
                                unbounded = False
                            vector = db.get_degree_vector_relation_histogram_bucket(
                                con,
                                relation,
                                join_attribute,
                                data_var,
                                lower,
                                upper,
                                domain_size_join_variable,
                                offset_domain_size_join_variable,
                                string=string,
                                unbounded=unbounded
                                )
                            vector = csr_matrix(vector)
                            X.append(vector)
                            map_mcv_to_rows[(relation.lower(), join_attribute.lower(), data_var.lower(), int(bucket_mcv_id), False)] = counter
                            if unbounded:
                                map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter
                            counter += 1

        dict_vectors[join_var] = {
            #"vectors": X,
            "X": vstack(X),
            "map_mcv_to_rows": map_mcv_to_rows,
            "map_unconstrained_relation": map_unconstrained_relation}
    con.close()
    return dict_vectors


def two_way_vectors_from_kway(benchmark: str, kway_vectors: dict, blocks: dict, mcv_directory=None):
    """The result of ``build_two_way_vectors`` assembled from the k-way degree vectors.

    ``build_two_way_vectors`` issues the same DuckDB queries as the k-way build
    (``data_preparation.build_degree_vectors``), only in a different row order. This function stacks
    the k-way rows (recorded in ``blocks`` by build_degree_vectors(..., blocks_out=blocks)) in the
    2-way order and rebuilds the 2-way row maps with the same loops, so X, map_mcv_to_rows and
    map_unconstrained_relation are identical to the queried ones (checked on JOBlight and STATS).
    """
    db = get_db_module(benchmark)
    mcv_directory = str(mcv_directory or default_paths(benchmark)[1])
    files_mcv = [f for f in os.listdir(mcv_directory) if f.endswith(".csv") and "mcv" in f]
    dict_vectors = {}
    for join_var in JOIN_VARS[benchmark]:
        parts, map_mcv_to_rows, map_unconstrained_relation, counter = [], {}, {}, 0
        for relation in db.relations_data_vars.keys():
            if relation.lower() not in db.join_variables[join_var].keys():
                continue
            for data_var in db.relations_data_vars[relation]:
                fname = f"{benchmark}_{relation}_{data_var}.csv"
                dvar = data_var.replace("_mcv", "").replace("_histogram", "")
                is_mcv = fname in files_mcv
                for join_attribute in db.join_variables[join_var][relation.lower()]:
                    rk = (relation.lower(), join_attribute.lower())
                    try:
                        start, stop, rows = blocks[(join_var, rk, fname)]
                    except KeyError:
                        raise KeyError(f"{fname} ({join_var}, {rk}) was not part of the k-way build; "
                                       "use build_two_way_vectors") from None
                    parts.append(kway_vectors[join_var][rk]["X"][start:stop])
                    for bucket_mcv_id, unconstrained in rows:
                        map_mcv_to_rows[(relation.lower(), join_attribute.lower(), dvar.lower(), bucket_mcv_id, is_mcv)] = counter
                        if unconstrained:
                            map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter
                        counter += 1
        dict_vectors[join_var] = {
            "X": vstack(parts, format="csr"),
            "map_mcv_to_rows": map_mcv_to_rows,
            "map_unconstrained_relation": map_unconstrained_relation}
    return dict_vectors


def gram_matrix(X, threads=None):
    """Dense X X^T (float64) of a sparse integer matrix, computed exactly in int64 in row blocks by
    ``threads`` threads (scipy's sparse product releases the GIL); equal to
    ``(X @ X.T).toarray().astype(np.float64)``."""
    from concurrent.futures import ThreadPoolExecutor

    X = csr_matrix(X)
    n = X.shape[0]
    threads = max(1, int(threads or 1))
    XT = X.T.tocsr()
    A = np.empty((n, n), dtype=np.float64)
    # split the rows into blocks of about equal work (sum over the row's nonzeros of the column nnz)
    col_nnz = np.diff(XT.indptr).astype(np.float64)
    work = np.zeros(n)
    rows_nz = np.flatnonzero(np.diff(X.indptr))
    if len(rows_nz):
        work[rows_nz] = np.add.reduceat(col_nnz[X.indices], X.indptr[rows_nz])
    cw = np.cumsum(work) + np.arange(1, n + 1) * 1e-9 * (work.sum() + 1)  # strictly increasing
    nblocks = threads * 4 if threads > 1 else 1
    bounds = np.unique(np.concatenate(([0], np.searchsorted(cw, cw[-1] * np.arange(1, nblocks) / nblocks), [n])))

    def block(a, b):
        A[a:b] = (X[a:b] @ XT).toarray()

    if threads == 1:
        for a, b in zip(bounds[:-1], bounds[1:]):
            block(a, b)
    else:
        with ThreadPoolExecutor(max_workers=threads) as ex:
            list(ex.map(lambda ab: block(*ab), zip(bounds[:-1], bounds[1:])))
    return A


def duplicate_rows(X):
    """(first, inverse, counts): X[first] are the distinct rows of X (first occurrence order) and
    X[i] == X[first][inverse[i]]; exact comparison of the sorted CSR rows."""
    X = csr_matrix(X)
    if not X.has_sorted_indices:
        X = X.sorted_indices()
    seen, first, inverse = {}, [], np.empty(X.shape[0], dtype=np.int64)
    ind, dat, ptr = X.indices, X.data, X.indptr
    for i in range(X.shape[0]):
        a, b = ptr[i], ptr[i + 1]
        key = (ind[a:b].tobytes(), dat[a:b].tobytes())
        g = seen.get(key)
        if g is None:
            g = seen[key] = len(first)
            first.append(i)
        inverse[i] = g
    first = np.asarray(first, dtype=np.int64)
    return first, inverse, np.bincount(inverse, minlength=len(first))


def svd_embed(dict_vectors, k=DEFAULT_SVD_K, random_state=0, verbose=True, solver="arpack", threads=None,
              timings=None, dedup=True):
    """X_hat = U sqrt(S) of the rank-k eigendecomposition of X X^T (per join variable).

    k: int, or {join_var: int}.
    solver: "arpack" = scipy.sparse.linalg.svds (the original implementation; slower);
            "dense" (default of build_tensors.py) = LAPACK divide-and-conquer eigh (dsyevd) of the
            dense X X^T, whose top-k eigenpairs are kept (same decomposition up to eigenvector signs
            and solver tolerance);
            "dense-evr" = the previous dense variant (dsyevr restricted to the top k; slower).
    threads: threads of the X X^T product (BLAS threads are set by the caller's environment).
    timings: optional dict, filled with {join_var: {"gram_s", "eigh_s", "n", "n_distinct"}}.
    dedup (dense solvers): identical rows of X (e.g. the whole-relation row that every MCV /
            histogram file of a relation has) are merged before the eigendecomposition: with
            multiplicities c, the eigenpairs (w, v) of diag(sqrt(c)) G diag(sqrt(c)) (G = Gram of the
            distinct rows) give those of X X^T as u = v[inverse] / sqrt(c[inverse]) -- the same
            decomposition, on a smaller matrix (STATS users_id 5740 -> 5109 rows).
    """
    for join_var in list(dict_vectors.keys()):
        kk = k[join_var] if isinstance(k, dict) else k
        t0 = time.time()
        X = dict_vectors[join_var]["X"]
        n = X.shape[0]
        first = inverse = None
        if solver in ("dense", "dense-evr"):
            from scipy.linalg import eigh

            if dedup:
                first, inverse, counts = duplicate_rows(X)
                if len(first) > 0.97 * n:  # (almost) no duplicates: not worth it
                    first = inverse = None
            if first is None:
                A = gram_matrix(X, threads)
            else:
                sc = np.sqrt(counts.astype(np.float64))
                A = gram_matrix(csr_matrix(X)[first], threads)
                A *= sc[:, None]
                A *= sc[None, :]
            t1 = time.time()
            m = A.shape[0]
            k_out = min(kk, n)  # columns of X_hat, as without dedup
            kk = min(k_out, m)
            if verbose:
                print(f"{solver} {join_var}: XXT {n}x{n} ({m} distinct rows), k={kk}")
            if solver == "dense":
                w, U = eigh(A, driver="evd", overwrite_a=True, check_finite=False)
                w, U = w[m - kk:], U[:, m - kk:]
            else:
                w, U = eigh(A, subset_by_index=[m - kk, m - 1], overwrite_a=True, check_finite=False)
            del A
            if first is not None:
                U = U[inverse] / sc[inverse][:, None]
            X_hat_uid = U * np.sqrt(np.clip(w, 0.0, None))
            del U
            if k_out > kk:  # more columns than distinct rows: the remaining eigenvalues are 0
                X_hat_uid = np.hstack([np.zeros((n, k_out - kk)), X_hat_uid])
        else:
            X_sparse_uid = csr_matrix(dict_vectors[join_var]["X"])
            XXT = X_sparse_uid @ X_sparse_uid.T
            t1 = time.time()
            if verbose:
                print(f"{solver} {join_var}: XXT {XXT.shape}, k={kk}")
            U, S, V = svds(XXT, k=kk, random_state=random_state)
            X_hat_uid = U @ np.diag(np.sqrt(S))
        dict_vectors[join_var]["X_hat"] = X_hat_uid.astype(np.float32)
        if timings is not None:
            timings[join_var] = {"gram_s": round(t1 - t0, 3), "eigh_s": round(time.time() - t1, 3), "n": int(n),
                                 "n_distinct": int(len(first)) if first is not None else int(n)}

        try:
            del dict_vectors[join_var]["X"]
        except:
            pass
    return dict_vectors


def prepare_tensor_decompositions_svd(benchmark: str, k=DEFAULT_SVD_K, db_path=None, mcv_directory=None,
                                      output_dir=None, verbose=True, random_state=0, solver="arpack",
                                      dict_vectors=None, threads=None, dedup=True):
    """Paper entry point. Returns {"degree_vectors_s", "factorization_s", "save_s", "per_join_var"}.

    dict_vectors: the 2-way vectors if already built (e.g. two_way_vectors_from_kway); otherwise
    they are queried from the database (build_two_way_vectors). They are consumed (X is deleted).
    """
    t0 = time.time()
    if dict_vectors is None:
        dict_vectors = build_two_way_vectors(benchmark, db_path, mcv_directory, verbose=verbose)
    t1 = time.time()
    per_jv = {}
    dict_vectors = svd_embed(dict_vectors, k=k, random_state=random_state, verbose=verbose, solver=solver,
                             threads=threads, timings=per_jv, dedup=dedup)
    t2 = time.time()
    output_dir = output_dir or (OUTPUT_DIR / "tensor_objs")
    os.makedirs(output_dir, exist_ok=True)
    atomic_pickle_dump(dict_vectors, os.path.join(str(output_dir), f"dict_vectors_two_way_join_{benchmark}.pkl"))
    t3 = time.time()
    return {"degree_vectors_s": t1 - t0, "factorization_s": t2 - t1, "save_s": t3 - t2, "per_join_var": per_jv}
