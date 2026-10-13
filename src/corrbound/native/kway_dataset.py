"""Flatten a k-way tensor pickle (`dict_vectors_k_way_join_<bench>_<R>.pkl`) into the
global-CSR layout the C kernels index (one CSR count matrix per (join var class,
relation, join column) = "gid").

Used by export_tensor_blob.py. Counts are always widened to uint32 (STATS/JOBlight
pickles store uint16; the C kernels read uint32), and D is the MAXIMUM matrix width (columns
beyond a narrower matrix are implicit zeros, so the inner products are unchanged).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix, issparse


@dataclass
class KwayDataset:
    D: int                 # max number of columns over all matrices
    mats: list             # gid -> CSR (uint32 data, sorted indices)
    supp: list             # gid -> {k: (N,) float64 supplement column}, k in 3,4,5
    nrows: np.ndarray      # gid -> number of rows
    max_count: int         # max count value (dtype witness)


def build_p3_dataset(dict_vectors) -> tuple[KwayDataset, dict]:
    """Returns (dataset, gidmap) with gidmap[(jvc, rel, jv)] = gid, enumerated in pickle
    order (join var classes, then their (rel, jv) entries)."""
    mats, supp, nrows = [], [], []
    gidmap: dict = {}
    D = 0
    maxc = 0
    for jvc in dict_vectors.keys():
        for relkey, sub in dict_vectors[jvc].items():
            if not (isinstance(relkey, tuple) and len(relkey) == 2):
                continue
            rel, jv = relkey
            X = sub.get("X_hat")
            if X is None:
                continue
            X = (X if issparse(X) else csr_matrix(X)).tocsr()
            if X.nnz:
                if X.data.min() < 0:
                    raise ValueError(f"negative count in {jvc}/{relkey}")
                maxc = max(maxc, int(X.data.max()))
            gid = len(mats)
            mats.append(X)
            s = {}
            for k in (3, 4, 5):
                col = sub.get(f"X_hat_supplement_{k}")
                if col is not None:
                    col = col.toarray().ravel() if issparse(col) else np.asarray(col).ravel()
                    s[k] = col.astype(np.float64)
            supp.append(s)
            gidmap[(str(jvc), str(rel).lower(), str(jv).lower())] = gid
            nrows.append(X.shape[0])
            D = max(D, int(X.shape[1]))
    if maxc >= 2**31:
        raise ValueError(f"counts >= 2^31 (max={maxc}); the C kernels read uint32 and widen via int32")
    mats2 = []
    for m in mats:
        m = m.astype(np.uint32).tocsr()
        m.sort_indices()
        mats2.append(m)
    return KwayDataset(D=D, mats=mats2, supp=supp, nrows=np.asarray(nrows), max_count=maxc), gidmap
