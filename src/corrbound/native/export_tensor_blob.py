"""Export a benchmark's tensor decomposition (k-way pickle + 2-way SVD pickle) to the
compact, mmap-able `tensor_<R>.bin` blob defined in tensor_blob.py (consumed by
tensor_ip.c), and optionally round-trip verify the Python loader against the pickles.

The (relation, join column) -> join-var-class map comes from
corrbound.tensor.db_<benchmark>, the pickles are read from
output/tensor_objs/dict_vectors_{k_way_join_<bench>_<R>,two_way_join_<bench>}.pkl,
uint16 counts are widened to uint32, D = max matrix width, and the data-variable
index covers the data vars of BOTH pickles.

Use via:  python -m corrbound.native.export_blobs --benchmark stats --R 15000
"""
from __future__ import annotations

import importlib
import pickle

import numpy as np
from scipy.sparse import csr_matrix, issparse

from corrbound.native import tensor_blob as tb
from corrbound.native.kway_dataset import build_p3_dataset


def benchmark_join_map(benchmark: str) -> dict:
    """(relation, join column) [lowercase] -> join var class, from corrbound.tensor.db_<bench>."""
    return importlib.import_module(f"corrbound.tensor.db_{benchmark}").map_rel_join_col_to_join_var


def load_pickles(kway_path: str, twoway_path: str):
    with open(kway_path, "rb") as f:
        dv = pickle.load(f)
    with open(twoway_path, "rb") as f:
        dv2 = pickle.load(f)
    return dv, dv2


def _pad(b: bytes) -> bytes:
    r = (-len(b)) % tb._ALIGN
    return b + (b"\0" * r)


def build_blob(path: str, dv: dict, dv2: dict, map_join: dict) -> dict:

    # ---- k-way global CSR (from build_p3_dataset) ----
    ds, gidmap = build_p3_dataset(dv)
    mats = ds.mats
    n_gid = len(mats)
    D = int(ds.D)

    lens = np.concatenate([np.diff(X.indptr) for X in mats]).astype(np.int64)
    row_ptr = np.empty(lens.size + 1, dtype="<i8"); row_ptr[0] = 0
    np.cumsum(lens, out=row_ptr[1:])
    csr_data = np.concatenate([X.data for X in mats]).astype("<u4", copy=False)
    csr_col = np.concatenate([X.indices for X in mats]).astype("<u4", copy=False)
    row_base = np.concatenate([[0], np.cumsum(ds.nrows)]).astype("<i8")
    total_rows = int(row_base[-1])
    nnz = int(csr_data.size)
    assert total_rows == lens.size

    # ---- supplement tables (== FastKwayIP.prepare supp_flat / supp2d, pres2d) ----
    supp2d = np.zeros((3, total_rows), dtype="<f8")
    pres2d = np.zeros((3, total_rows), dtype="u1")
    for ki, kv in enumerate((3, 4, 5)):
        for gid in range(n_gid):
            col = ds.supp[gid].get(kv)
            if col is not None:
                b = int(row_base[gid]); n = len(col)
                supp2d[ki, b:b + n] = col
                pres2d[ki, b:b + n] = 1

    # ---- invert gidmap: gid -> (jvc, rel, jv); mark canonical gids ----
    # A (rel,jv) can have several gids (e.g. title.id under movie_id AND
    # linked_movie_id). The production resolve always uses the CANONICAL jvc
    # (map_rel_join_col_to_join_var[(rel,jv)]); only that gid is resolved to.
    gid_info = [None] * n_gid
    for (jvc, rel, jv), gid in gidmap.items():
        gid_info[gid] = (jvc, rel, jv)
    canonical = np.zeros(n_gid, dtype=bool)
    canon_gid = {}   # (rel,jv) -> canonical gid
    for gid in range(n_gid):
        jvc, rel, jv = gid_info[gid]
        if map_join.get((rel, jv)) == jvc:
            canonical[gid] = True
            canon_gid[(rel, jv)] = gid

    # ---- 2-way jvc list + X_hat pool ----
    jvc2_list = list(dv2.keys())
    jvc2_index = {j: i for i, j in enumerate(jvc2_list)}
    twox_dir = np.zeros((len(jvc2_list), 4), dtype="<i4")
    twox_parts = []
    off = 0
    for i, jvc in enumerate(jvc2_list):
        X = dv2[jvc]["X_hat"]
        X = np.ascontiguousarray(np.asarray(X, dtype=np.float32))
        assert X.ndim == 2
        n_rows, rank = X.shape
        assert off + X.size < 2**31, "2-way embedding pool exceeds int32 offsets"
        twox_dir[i] = (rank, n_rows, off, 0)
        twox_parts.append(X.ravel())
        off += X.size
    twox_pool = (np.concatenate(twox_parts) if twox_parts else np.zeros(0, dtype=np.float32)).astype("<f4")
    twox_pool_floats = int(twox_pool.size)

    # ---- string pool: rel/jv per gid + data_var strings (k-way AND 2-way maps) ----
    strset = set()
    for (jvc, rel, jv) in gid_info:
        strset.add(rel); strset.add(jv)
    dv_set = set()
    for gid in range(n_gid):
        if not canonical[gid]:
            continue
        jvc, rel, jv = gid_info[gid]
        for (data_var, bucket, is_mcv) in dv[jvc][(rel, jv)]["map_mcv_to_rows"]:
            dv_set.add(data_var)
        for (r2, j2, data_var, bucket, is_mcv) in dv2.get(jvc, {}).get("map_mcv_to_rows", {}):
            if r2 == rel and j2 == jv:
                dv_set.add(data_var)
    strset |= dv_set
    strpool = sorted(strset)
    sid = {s: i for i, s in enumerate(strpool)}

    # data_var pool (index space for the packed key)
    dv_names = sorted(dv_set)
    dv_index = {s: i for i, s in enumerate(dv_names)}
    dvpool = np.array([sid[s] for s in dv_names], dtype="<i4")

    # ---- gid table: rel_sid, jv_sid, jvc2, kunc, tunc, nrows, canonical, pad ----
    gidtab = np.zeros((n_gid, 8), dtype="<i4")
    for gid in range(n_gid):
        jvc, rel, jv = gid_info[gid]
        sub = dv[jvc][(rel, jv)]
        kunc = int(sub["map_unconstrained_relation"][(rel, jv)])
        tunc = int(dv2[jvc]["map_unconstrained_relation"][(rel, jv)])
        gidtab[gid] = (sid[rel], sid[jv], jvc2_index[jvc], kunc, tunc,
                       int(ds.nrows[gid]), 1 if canonical[gid] else 0, 0)

    # ---- k-way map: (gid, dv_index, bucket, is_mcv) -> krow (canonical gids) ----
    kk, kv = [], []
    for gid in range(n_gid):
        if not canonical[gid]:
            continue
        jvc, rel, jv = gid_info[gid]
        for (data_var, bucket, is_mcv), krow in dv[jvc][(rel, jv)]["map_mcv_to_rows"].items():
            kk.append(tb.pack_key(gid, dv_index[data_var], int(bucket), 1 if is_mcv else 0))
            kv.append(int(krow))
    kk = np.asarray(kk, dtype="<u8"); kv = np.asarray(kv, dtype="<i4")
    order = np.argsort(kk, kind="stable")
    kmap_key = np.ascontiguousarray(kk[order]); kmap_val = np.ascontiguousarray(kv[order])
    assert len(np.unique(kmap_key)) == len(kmap_key), "k-way key collision"

    # ---- 2-way map: (gid, dv_index, bucket, is_mcv) -> tworow (canonical gids) ----
    # pull each canonical gid's rows ONLY from its canonical jvc's 2-way map.
    tk, tv = [], []
    for gid in range(n_gid):
        if not canonical[gid]:
            continue
        jvc, rel, jv = gid_info[gid]
        for (r2, j2, data_var, bucket, is_mcv), tworow in dv2[jvc]["map_mcv_to_rows"].items():
            if r2 != rel or j2 != jv:
                continue
            di = dv_index.get(data_var)
            if di is None:
                continue
            tk.append(tb.pack_key(gid, di, int(bucket), 1 if is_mcv else 0))
            tv.append(int(tworow))
    tk = np.asarray(tk, dtype="<u8"); tv = np.asarray(tv, dtype="<i4")
    order = np.argsort(tk, kind="stable")
    twomap_key = np.ascontiguousarray(tk[order]); twomap_val = np.ascontiguousarray(tv[order])
    assert len(np.unique(twomap_key)) == len(twomap_key), "2-way key collision"

    # ---- strpool bytes ----
    enc = [s.encode("utf-8") for s in strpool]
    offs = np.zeros(len(enc) + 1, dtype="<u4")
    for i, e in enumerate(enc):
        offs[i + 1] = offs[i] + len(e)
    strpool_bytes = offs.tobytes() + b"".join(enc)

    # ---- assemble ----
    sections = []
    cur = tb.HDR_SIZE
    cur += (-cur) % tb._ALIGN

    def place(b: bytes):
        nonlocal cur
        start = cur
        pb = _pad(b)
        sections.append((start, pb))
        cur += len(pb)
        return start

    strpool_off = place(strpool_bytes)
    gidtab_off = place(gidtab.tobytes())
    rowbase_off = place(row_base.tobytes())
    csr_data_off = place(csr_data.tobytes())
    csr_col_off = place(csr_col.tobytes())
    row_ptr_off = place(row_ptr.tobytes())
    supp_off = place(supp2d.tobytes())
    pres_off = place(pres2d.tobytes())
    dvpool_off = place(dvpool.tobytes())
    kmap_off = place(kmap_key.tobytes() + kmap_val.tobytes())
    twomap_off = place(twomap_key.tobytes() + twomap_val.tobytes())
    twox_dir_off = place(twox_dir.tobytes())
    twox_pool_off = place(twox_pool.tobytes())

    assert n_gid < (1 << 24) and len(dv_names) < (1 << 12), "key packing overflow"
    hdr = dict(
        magic=tb.MAGIC, version=tb.VERSION, D=D, n_gid=n_gid, n_jvc2=len(jvc2_list),
        n_dv=len(dv_names), total_rows=total_rows, nnz=nnz,
        strpool_off=strpool_off, strpool_count=len(strpool),
        gidtab_off=gidtab_off, rowbase_off=rowbase_off,
        csr_data_off=csr_data_off, csr_col_off=csr_col_off, row_ptr_off=row_ptr_off,
        supp_off=supp_off, pres_off=pres_off, dvpool_off=dvpool_off,
        kmap_off=kmap_off, kmap_n=len(kmap_key),
        twomap_off=twomap_off, twomap_n=len(twomap_key),
        twox_dir_off=twox_dir_off, twox_pool_off=twox_pool_off, twox_pool_floats=twox_pool_floats,
    )
    with open(path, "wb") as f:
        f.write(tb.pack_header(hdr))
        pos = tb.HDR_SIZE
        for (start, b) in sections:
            if start > pos:
                f.write(b"\0" * (start - pos))
            f.write(b)
            pos = start + len(b)
    return hdr


# ---------------------------------------------------------------------------
def verify_roundtrip(path, dv: dict, dv2: dict, map_join: dict):
    """Round-trip: the Python loader must reproduce the pickle resolution."""
    blob = tb.load_tensor_blob(path)

    # 1. CSR row-count / nnz sanity vs live mats
    ds, gidmap = build_p3_dataset(dv)
    assert blob.n_gid == len(ds.mats)
    assert blob.total_rows == int(np.sum(ds.nrows))
    assert blob.nnz == int(sum(X.nnz for X in ds.mats))

    # 2. every CANONICAL k-way map entry resolves identically (gid,krow) + CSR row
    n_checked = 0
    for (jvc, rel, jv), gid in gidmap.items():
        if map_join.get((rel, jv)) != jvc:
            continue  # non-canonical gid: never resolved to
        assert blob.find_gid(rel, jv) == gid, f"find_gid {rel}.{jv} -> {blob.find_gid(rel,jv)} != {gid}"
        sub = dv[jvc][(rel, jv)]
        # unconstrained
        assert blob.gidtab[gid, 3] == sub["map_unconstrained_relation"][(rel, jv)]
        Xk = sub["X_hat"]
        if not issparse(Xk):
            Xk = csr_matrix(Xk)
        Xk = Xk.tocsr(); Xk.sort_indices()
        for (data_var, bucket, is_mcv), krow in sub["map_mcv_to_rows"].items():
            di = blob.find_dv(data_var)
            key = tb.pack_key(gid, di, int(bucket), 1 if is_mcv else 0)
            got = blob.kmap_lookup(int(key))
            assert got == krow, f"kmap {rel}.{jv} {data_var} {bucket} {is_mcv}: {got} != {krow}"
            # verify the CSR row (global) matches the pickle row's dense values
            grow = int(blob.row_base[gid]) + int(krow)
            s, e = int(blob.row_ptr[grow]), int(blob.row_ptr[grow + 1])
            rs, re = int(Xk.indptr[krow]), int(Xk.indptr[krow + 1])
            assert e - s == re - rs
            n_checked += 1
            if n_checked <= 200:
                assert np.array_equal(blob.csr_col[s:e], Xk.indices[rs:re].astype(np.uint32))
                assert np.array_equal(blob.csr_data[s:e], Xk.data[rs:re].astype(np.uint32))
    print(f"  k-way map/CSR entries checked: {n_checked}")

    # 3. 2-way map + X_hat rows resolve identically (canonical (rel,jv) only)
    n2 = 0
    for jvc in dv2:
        X2 = np.asarray(dv2[jvc]["X_hat"], dtype=np.float32)
        for (rel, jv, data_var, bucket, is_mcv), tworow in list(dv2[jvc]["map_mcv_to_rows"].items())[:4000]:
            if map_join.get((rel, jv)) != jvc:
                continue  # this (rel,jv) resolves via a different (canonical) jvc
            gid = blob.find_gid(rel, jv)
            if gid < 0:
                continue
            di = blob.find_dv(data_var)
            if di < 0:
                continue
            key = tb.pack_key(gid, di, int(bucket), 1 if is_mcv else 0)
            got = blob.twomap_lookup(int(key))
            assert got == tworow, f"twomap {rel}.{jv}: {got} != {tworow}"
            # verify the embedding row (indexed via this gid's canonical jvc2)
            jvc2_id = int(blob.gidtab[gid, 2])
            rank, nrows, poff, _ = blob.twox_dir[jvc2_id]
            row_blob = blob.twox_pool[poff + tworow * rank: poff + (tworow + 1) * rank]
            assert np.array_equal(row_blob, X2[tworow]), f"twox row mismatch {rel}.{jv}"
            n2 += 1
    print(f"  2-way map/X_hat entries checked: {n2}")

    # 4. supplement round-trip
    for ki, kv in enumerate((3, 4, 5)):
        for (jvc, rel, jv), gid in list(gidmap.items()):
            col = ds.supp[gid].get(kv)
            b = int(blob.row_base[gid])
            if col is not None:
                # bit-identical, including the NaN entries of some supplement rows of the pickle
                assert np.array_equal(blob.supp2d[ki, b:b + len(col)], col, equal_nan=True)
                assert blob.pres2d[ki, b:b + len(col)].all()
    print("  supplement round-trip OK")
    print("ROUND-TRIP PASS")

