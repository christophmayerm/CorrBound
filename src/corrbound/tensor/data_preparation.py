"""k-way degree-vector tensors (CorrBound-d / CorrBound-e preprocessing).

Builds, for every join variable and every (relation, join attribute), one degree vector per
MCV value / histogram bucket (queried from the DuckDB database), then keeps the R columns with
the largest greedy weight (``tensor_decomp_greedy``) and stores the l3/l4/l5 norms of the
dropped columns as upper-bound supplements. R >= domain size (e.g. 9000000) keeps every column
(= CorrBound-e, exact degree vectors).

Output: ``<output_dir>/dict_vectors_k_way_join_<benchmark>_<R>.pkl``.

Two implementations of the decomposition, selected by ``decompose_and_save(..., impl=...)``:
  * "paper": ``tensor_decomp_greedy``, the original implementation;
  * "fast" (default): ``tensor_decomp_greedy_fast``, same arithmetic (bit-identical column
    weights, the same argsort, the same int64 supplement arithmetic), computed from
    each matrix's nonzeros once and with the relations in parallel threads. The pickles of both
    are byte-identical (md5-checked for all JOBlight and STATS ranks).
Other changes to the paper module: explicit paths (no reliance on the working directory /
BENCHMARK env var), a read-only DB connection, a split into ``build_degree_vectors`` +
``decompose_and_save`` (so that several R share one vector build), row-block bookkeeping for the
2-way step (``blocks_out``) and atomic pickle writes. ``prepare_tensor_decompositions(Rs,
benchmark)`` keeps its old signature.
"""

import duckdb
import os
from corrbound.config.paths import CorrBoundPaths

DATA_DIR = CorrBoundPaths.DATA_DIR
OUTPUT_DIR = CorrBoundPaths.OUTPUT_DIR

import numpy as np
import pandas as pd
import pickle
from scipy.sparse import csr_matrix, vstack
import copy
from itertools import combinations
import time

JOIN_VARS = {"joblight": ["movie_id"], "stats": ["users_id", "posts_id"]}


def get_db_module(benchmark: str):
    if benchmark == "joblight":
        import corrbound.tensor.db_joblight as db
    elif benchmark == "stats":
        import corrbound.tensor.db_stats as db
    else:
        raise ValueError(f"No tensor db module for benchmark {benchmark!r}")
    return db


def default_paths(benchmark: str):
    """(db_path, mcv_directory) used by the paper runs."""
    return DATA_DIR / f"duckdb/{benchmark}_duckdb.db", DATA_DIR / f"datasets/mcvs/mcv_{benchmark}"


def contains_colons(string):
    try:
        if ":" in str(string):
            return True
    except:
        return False


def tensor_decomp_greedy(dict_vectors, R=15000, verbose=True):

    join_vars = list(dict_vectors.keys())

    dict_vectors_copy = copy.deepcopy(dict_vectors)

    for join_var in join_vars:

        if verbose:
            print("Processing join variable: ", join_var)

        matrices = []
        for k, v in dict_vectors[join_var].items():
            matrices.append(v["X"])

        col_sums = np.zeros((len(matrices), matrices[0].shape[1]))

        for i in range(len(matrices)):
            col_sums[i] = matrices[i].sum(axis=0)

        combs_6 = list(combinations(range(len(matrices)), 6))
        combs_5 = list(combinations(range(len(matrices)), 5))
        combs_4 = list(combinations(range(len(matrices)), 4))
        combs_3 = list(combinations(range(len(matrices)), 3))

        combs = [combs_6, combs_5, combs_4, combs_3]

        col_weights = np.zeros(matrices[0].shape[1])

        for comb in combs:
            for c in comb:
                row_idx = list(c)
                col_weights += col_sums[row_idx, :].prod(axis=0)

        # 1. collect all relations for join_var
        relation_matrices = []
        relation_keys = dict_vectors_copy[join_var].keys()

        for relation_key in relation_keys:
            relation_matrices.append(dict_vectors_copy[join_var][relation_key]["X"])

        idxs = np.argsort(col_weights)[::-1].astype(int)
        idxs_include = idxs[:int(R)]
        idxs_exclude = idxs[int(R):]

        # truncation
        for relation_key in relation_keys:
            dict_vectors_copy[join_var][relation_key]["X_hat"] = csr_matrix(dict_vectors_copy[join_var][relation_key]["X"][:, idxs_include])

        # upper bound
        for relation_key in relation_keys:
            # add l3 norm
            X_hat_supplement_3 = np.power(
                dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude].multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).sum(axis=1), 1/3)
            dict_vectors_copy[join_var][relation_key]["X_hat_supplement_3"] = csr_matrix(X_hat_supplement_3)

            # add l4 norm
            X_hat_supplement_4 = np.power(
                dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude].multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).sum(axis=1), 1/4)
            dict_vectors_copy[join_var][relation_key]["X_hat_supplement_4"] = csr_matrix(X_hat_supplement_4)

            # add l5 norm
            X_hat_supplement_5 = np.power(
                dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude].multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).multiply(
                    dict_vectors_copy[join_var][relation_key]["X"][:, idxs_exclude]).sum(axis=1), 1/5)
            dict_vectors_copy[join_var][relation_key]["X_hat_supplement_5"] = csr_matrix(X_hat_supplement_5)

    return dict_vectors_copy, col_weights, matrices


def build_degree_vectors(benchmark: str, db_path=None, mcv_directory=None, verbose=True, blocks_out=None):
    """One degree vector per (join_var, relation, join attribute, MCV value / histogram bucket).

    blocks_out (optional dict): filled with {(join_var, (relation, attribute), csv file name):
    (first row, end row, [(mcv/bucket id, unconstrained?) per row])}, which lets
    data_preparation_svd.two_way_vectors_from_kway reuse these vectors for the 2-way step
    instead of querying the database a second time.
    """
    db = get_db_module(benchmark)
    d_db, d_mcv = default_paths(benchmark)
    db_path = str(db_path or d_db)
    mcv_directory = str(mcv_directory or d_mcv)

    # read-only: several processes may read the benchmark DB concurrently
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
        dict_vectors[join_var] = {}
        relations = list(db.join_variables[join_var].keys())
        domain_size_join_variable = db.domain_sizes_join_variables[join_var][2]
        offset_domain_size_join_variable = db.shift_domain_variables[join_var]

        for relation in relations:
            join_attributes = db.join_variables[join_var][relation]

            for join_attribute in join_attributes:
                # matrices are stored on this level
                # (relation, join_attribute)
                X  = []
                map_mcv_to_rows = {}
                map_unconstrained_relation = {}
                counter = 0

                dict_vectors[join_var][(relation.lower(), join_attribute.lower())] = {}

                for r in db.relations_data_vars.keys():

                    if r.lower() != relation.lower():
                        continue

                    for data_var in db.relations_data_vars[r]:

                        file_name = f"{mcv_directory}/{benchmark}_{r}_{data_var}.csv"
                        data_var = data_var.replace("_mcv", "").replace("_histogram", "")
                        if verbose:
                            print(file_name)
                        block_start, block_rows = counter, []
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

                                map_mcv_to_rows[(data_var.lower(), int(bucket_mcv_id), True)] = counter
                                block_rows.append((int(bucket_mcv_id), bool(np.isnan(value))))
                                if np.isnan(value):
                                    map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter

                                vector = csr_matrix(vector)
                                X.append(vector)
                                counter += 1

                        elif file_name.split("/")[-1] in files_hist:
                            if r.lower() != relation.lower():
                                continue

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
                                map_mcv_to_rows[(data_var.lower(), int(bucket_mcv_id), False)] = counter
                                block_rows.append((int(bucket_mcv_id), bool(unbounded)))
                                if unbounded:
                                    map_unconstrained_relation[(relation.lower(), join_attribute.lower())] = counter
                                counter += 1
                        else:
                            continue
                        if blocks_out is not None:
                            blocks_out[(join_var, (relation.lower(), join_attribute.lower()), file_name.split("/")[-1])] = (
                                block_start, counter, block_rows)

                dict_vectors[join_var][(relation.lower(), join_attribute.lower())] = {
                    "vectors": X,
                    "X": vstack(X),
                    "map_mcv_to_rows": map_mcv_to_rows,
                    "map_unconstrained_relation": map_unconstrained_relation}
    con.close()
    return dict_vectors


def atomic_pickle_dump(obj, path):
    """Write to <path>.tmp.<pid> then rename, so concurrent readers never see a partial file."""
    path = str(path)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def column_weights(matrices):
    """Greedy column weight of ``tensor_decomp_greedy``: sum over all 6-, 5-, 4- and 3-subsets S of the
    relations of prod_{i in S} col_sum_i (float64).

    Same floating-point operations in the same order as the paper code (subsets in the order of
    itertools.combinations, 6-subsets first; each product left to right, as numpy's prod(axis=0)),
    so the result is bit-identical; only shared prefix products are reused instead of recomputed.
    """
    col_sums = np.zeros((len(matrices), matrices[0].shape[1]))
    for i in range(len(matrices)):
        col_sums[i] = matrices[i].sum(axis=0)
    col_weights = np.zeros(matrices[0].shape[1])
    prefix = {}

    def prod(c):
        if len(c) == 1:
            return col_sums[c[0]]
        p = prefix.get(c)
        if p is None:
            p = prod(c[:-1]) * col_sums[c[-1]]
            prefix[c] = p
        return p

    for k in (6, 5, 4, 3):
        for c in combinations(range(len(matrices)), k):
            col_weights += prod(c)
    prefix.clear()
    return col_weights


def _row_sums_int64(values, indptr):
    """Row sums of per-nonzero int64 values, identical to scipy's int64 ``.sum(axis=1)``
    (np.add.reduceat). The prefix-sum difference equals the per-row sum because int64
    arithmetic is modulo 2**64."""
    cs = np.zeros(len(values) + 1, dtype=values.dtype)
    np.cumsum(values, out=cs[1:])
    return cs[indptr[1:]] - cs[indptr[:-1]]


def _holder_supplement(row_sums, p):
    """csr_matrix(np.power(<(n,1) np.matrix of row sums>, 1/p)) exactly as in tensor_decomp_greedy."""
    return csr_matrix(np.power(np.matrix(row_sums.reshape(-1, 1)), 1 / p))


def _truncate_relation(X, include_mask_cols, idxs_include, n_exclude):
    """One (relation, join attribute): X_hat (sorted CSR, dtype of X) and the l3/l4/l5 supplements.

    Equivalent to ``csr_matrix(X[:, idxs_include])`` followed by the in-place index sort that
    ``X_hat.max()`` triggers in the paper code, and to
    ``np.power(X[:, idxs_exclude]**p .sum(axis=1), 1/p)`` for p = 3, 4, 5; computed from X's
    nonzeros once instead of 13 column slices and 12 elementwise products.
    """
    # X_hat: the included columns in idxs_include order; per row sorted by the new column index
    Xh = X.tocsc()[:, idxs_include].tocsr()
    sup = {}
    if n_exclude == 0:
        zero = np.zeros(X.shape[0], dtype=X.dtype)
        for p in (3, 4, 5):
            sup[p] = _holder_supplement(zero, p)
        return Xh, sup
    excl = ~include_mask_cols[X.indices]
    d = np.where(excl, X.data, 0)
    dp = d * d
    for p in (3, 4, 5):
        dp = dp * d  # d**p in int64, as the elementwise products of tensor_decomp_greedy
        sup[p] = _holder_supplement(_row_sums_int64(dp, X.indptr), p)
    return Xh, sup


def tensor_decomp_greedy_fast(dict_vectors, R=15000, threads=None, verbose=False):
    """Same output as ``tensor_decomp_greedy`` + the uint16 cast of ``decompose_and_save``.

    Returns the reduced dict ready to pickle ({join_var: {(relation, attribute): {map_mcv_to_rows,
    map_unconstrained_relation, X_hat, X_hat_supplement_3/4/5}}}), byte-identical when pickled to
    the paper code's result (checked by md5 against pickles built with impl="paper").
    Relations of a join variable are processed in ``threads`` threads (numpy/scipy release the GIL).
    """
    from concurrent.futures import ThreadPoolExecutor

    threads = threads or min(8, os.cpu_count() or 1)
    out = {}
    for join_var in dict_vectors.keys():
        if verbose:
            print("Processing join variable: ", join_var)
        entries = dict_vectors[join_var]
        matrices = [v["X"] for v in entries.values()]
        if not all(np.issubdtype(m.dtype, np.integer) for m in matrices):
            raise TypeError("tensor_decomp_greedy_fast expects integer degree vectors; use impl='paper'")
        col_weights = column_weights(matrices)
        idxs = np.argsort(col_weights)[::-1].astype(int)
        idxs_include = idxs[:int(R)]
        n_exclude = len(idxs) - len(idxs_include)
        include_mask_cols = np.zeros(len(idxs), dtype=bool)
        include_mask_cols[idxs_include] = True

        keys = list(entries.keys())

        def work(key):
            return _truncate_relation(entries[key]["X"], include_mask_cols, idxs_include, n_exclude)

        with ThreadPoolExecutor(max_workers=max(1, min(threads, len(keys)))) as ex:
            results = list(ex.map(work, keys))

        out[join_var] = {}
        for key, (Xh, sup) in zip(keys, results):
            src = entries[key]
            if Xh.nnz and Xh.data.max() >= 65535:
                # no uint16 compression: keep the paper code's object (incl. its sort flags)
                Xh = csr_matrix(src["X"][:, idxs_include])
                print("Max value for", key, "is", Xh.max(), ". No compression.")
            else:
                Xh = Xh.astype(np.uint16)
            out[join_var][key] = {
                "map_mcv_to_rows": src["map_mcv_to_rows"],
                "map_unconstrained_relation": src["map_unconstrained_relation"],
                "X_hat": Xh,
                "X_hat_supplement_3": sup[3],
                "X_hat_supplement_4": sup[4],
                "X_hat_supplement_5": sup[5],
            }
    return out


def decompose_and_save(dict_vectors, R, benchmark: str, output_dir=None, verbose=True, impl="fast", threads=None,
                       save=True):
    """Greedy truncation to R columns + Hoelder supplements + uint16 compression, then pickle.

    impl="fast" (default): ``tensor_decomp_greedy_fast``; impl="paper": the original
    ``tensor_decomp_greedy`` (deepcopy, 13 column slices per relation). Both write byte-identical
    pickles. save=False skips the pickle write (timing repeats). Returns (decomp_s, save_s, path).
    """
    output_dir = output_dir or (OUTPUT_DIR / "tensor_objs")
    os.makedirs(output_dir, exist_ok=True)

    start_time = time.time()
    if impl == "fast":
        dict_vectors_reduced = tensor_decomp_greedy_fast(dict_vectors, R, threads=threads, verbose=verbose)
    elif impl == "paper":
        dict_vectors_reduced, col_weights, matrices = tensor_decomp_greedy(dict_vectors, R, verbose=verbose)
        # delete X and vectors
        for join_var in dict_vectors_reduced.keys():
            for relation_key in dict_vectors_reduced[join_var].keys():
                try:
                    del dict_vectors_reduced[join_var][relation_key]["X"]
                    del dict_vectors_reduced[join_var][relation_key]["vectors"]
                except:
                    pass

                max_value = dict_vectors_reduced[join_var][relation_key]["X_hat"].max()
                if max_value < 65535:
                    if verbose:
                        print(f"Converting {relation_key} to uint16")
                    dict_vectors_reduced[join_var][relation_key]["X_hat"] = dict_vectors_reduced[join_var][relation_key]["X_hat"].astype(np.uint16)
                else:
                    print("Max value for", relation_key, "is", max_value, ". No compression.")
    else:
        raise ValueError(f"impl must be 'fast' or 'paper', not {impl!r}")
    decomp_s = time.time() - start_time
    if verbose:
        print(f"Time taken: {decomp_s} seconds")

    # save as pickle dict_vectors_k_way_join_{benchmark}_{R}.pkl
    start_time = time.time()
    file_path = os.path.join(str(output_dir), f"dict_vectors_k_way_join_{benchmark}_{R}.pkl")
    if not save:
        return decomp_s, 0.0, None
    atomic_pickle_dump(dict_vectors_reduced, file_path)
    save_s = time.time() - start_time
    del dict_vectors_reduced
    return decomp_s, save_s, file_path


def prepare_tensor_decompositions(Rs: list[int], benchmark: str, db_path=None, mcv_directory=None,
                                  output_dir=None, verbose=True):
    """Paper entry point: build the degree vectors once, then one pickle per R.

    Returns {"degree_vectors_s": s, "decomposition_s": {R: s}, "save_s": {R: s}}.
    """
    start_time = time.time()
    dict_vectors = build_degree_vectors(benchmark, db_path, mcv_directory, verbose=verbose)
    times = {"degree_vectors_s": time.time() - start_time, "decomposition_s": {}, "save_s": {}}
    if verbose:
        print(f"Time taken: {times['degree_vectors_s']} seconds")

    for R in Rs:
        decomp_s, save_s, _ = decompose_and_save(dict_vectors, R, benchmark, output_dir, verbose=verbose)
        times["decomposition_s"][str(R)] = decomp_s
        times["save_s"][str(R)] = save_s
    return times
