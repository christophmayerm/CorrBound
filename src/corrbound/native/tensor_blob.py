"""On-disk binary contract `tensor_<R>.bin` for the ALL-C tensor inner-product path
(mmap-able, little-endian). Written by export_tensor_blob.py, read by tensor_ip.c. Note: the 2-way pool offset is
stored as int32 (export asserts < 2^31 floats); CSR counts are uint32.

This blob serializes everything the C tensor-IP kernel needs so the whole
per-query path (enumeration + idx resolution + 2-way SVD dots
+ k>=3 IP over the global CSR + assembly) runs natively:

  (1) the k-way global CSR (data uint32, col uint32, row_ptr int64) built by
      kway_dataset.py,
      plus row_base (gid -> global row0) and the per-(arity) supplement tables
      (supp2d float64[3*total_rows], pres2d uint8[3*total_rows]);
  (2) the 2-way SVD embeddings per join-var-class (float32 matrices, per-jvc rank)
      and, per gid, its 2-way jvc id + unconstrained row;
  (3) the get_cached_index mapping as sorted (packed-u64 key -> row) tables, one
      for the k-way pickle (kmap) and one for the 2-way pickle (twomap). The key
      packs (gid, data_var_index, bucket, is_mcv); resolution is a binary search;
  (4) per-gid metadata: (rel, jv) strings (sids), 2-way jvc id, unconstrained
      rows, nrows.

A Python loader (load_tensor_blob) reconstructs numpy views for round-trip
verification, proving the byte contract before the C reader consumes the same
bytes.

Key packing (u64):  (gid << 40) | (dv_index << 28) | (bucket << 1) | is_mcv
  gid < 2^24, dv_index < 2^12, bucket < 2^27, is_mcv in {0,1}.
"""
from __future__ import annotations

import struct

import numpy as np

MAGIC = 0x54495042  # 'TIPB'
VERSION = 1
_ALIGN = 64  # keep CSR / f32 sections cache-line aligned for the kernel

# The map_mcv_to_rows tables contain a NONMCV-default key with bucket == -1 (the
# lookup_bucket the production resolver uses for a non-MCV equality value). Bias
# the bucket by +1 so it is a non-negative field in the packed key. Never queried
# at resolve time (the most-selective predicate is always a real MCV/RANGE bucket),
# but present in the exported map, so it must be representable. C mirrors this.
BUCKET_BIAS = 1


def pack_key(gid, dv_index, bucket, is_mcv):
    """Pack (gid, dv_index, bucket+BIAS, is_mcv) -> u64 (numpy-vectorised safe)."""
    gid = np.asarray(gid, dtype=np.int64).astype(np.uint64)
    dv_index = np.asarray(dv_index, dtype=np.int64).astype(np.uint64)
    bucket = (np.asarray(bucket, dtype=np.int64) + BUCKET_BIAS).astype(np.uint64)
    is_mcv = np.asarray(is_mcv, dtype=np.int64).astype(np.uint64)
    return (gid << np.uint64(40)) | (dv_index << np.uint64(28)) | (bucket << np.uint64(1)) | is_mcv


# ---- header: u64 fields (little-endian) ----
_HDR_FIELDS = [
    "magic", "version", "D", "n_gid", "n_jvc2", "n_dv",
    "total_rows", "nnz",
    "strpool_off", "strpool_count",
    "gidtab_off",                       # int32[n_gid*8]: rel_sid, jv_sid, jvc2, kunc, tunc, nrows, canonical, pad
    "rowbase_off",                      # int64[n_gid+1]
    "csr_data_off",                     # uint32[nnz]
    "csr_col_off",                      # uint32[nnz]
    "row_ptr_off",                      # int64[total_rows+1]
    "supp_off",                         # float64[3*total_rows]  (k=3,4,5)
    "pres_off",                         # uint8[3*total_rows]
    "dvpool_off",                       # int32[n_dv]  (sids of data_var strings)
    "kmap_off", "kmap_n",               # (u64 key, i32 val) sorted by key
    "twomap_off", "twomap_n",
    "twox_dir_off",                     # int32[n_jvc2*4]: rank, n_rows, off_lo, off_hi  (off = int64 split)
    "twox_pool_off", "twox_pool_floats",  # float32[twox_pool_floats]
]
_HDR_FMT = "<" + "Q" * len(_HDR_FIELDS)
HDR_SIZE = struct.calcsize(_HDR_FMT)


def pack_header(vals: dict) -> bytes:
    return struct.pack(_HDR_FMT, *[int(vals[f]) for f in _HDR_FIELDS])


def unpack_header(buf) -> dict:
    return dict(zip(_HDR_FIELDS, struct.unpack_from(_HDR_FMT, buf, 0)))


# ---------------------------------------------------------------------------
class TensorBlob:
    """Reconstructed numpy views over the blob (round-trip / parity reference)."""

    __slots__ = ("h", "D", "n_gid", "n_jvc2", "total_rows", "nnz",
                 "strpool", "gidtab", "row_base", "csr_data", "csr_col",
                 "row_ptr", "supp2d", "pres2d", "dvpool", "dv_names",
                 "kmap_key", "kmap_val", "twomap_key", "twomap_val",
                 "twox_dir", "twox_pool", "gid_rel", "gid_jv")

    def _S(self, sid):
        return "" if sid < 0 else self.strpool[sid]

    def find_gid(self, rel, jv):
        """Canonical gid for (rel,jv): the one whose jvc == the canonical jvc.
        A (rel,jv) may have several gids (e.g. title.id under movie_id AND
        linked_movie_id); only the canonical one is ever resolved to."""
        for g in range(self.n_gid):
            if self.gid_rel[g] == rel and self.gid_jv[g] == jv and self.gidtab[g, 6] == 1:
                return g
        return -1

    def find_dv(self, dvar):
        for i in range(len(self.dv_names)):
            if self.dv_names[i] == dvar:
                return i
        return -1

    def kmap_lookup(self, key):
        i = int(np.searchsorted(self.kmap_key, np.uint64(key)))
        if i < len(self.kmap_key) and self.kmap_key[i] == np.uint64(key):
            return int(self.kmap_val[i])
        return None

    def twomap_lookup(self, key):
        i = int(np.searchsorted(self.twomap_key, np.uint64(key)))
        if i < len(self.twomap_key) and self.twomap_key[i] == np.uint64(key):
            return int(self.twomap_val[i])
        return None


def load_tensor_blob(path: str) -> TensorBlob:
    with open(path, "rb") as f:
        buf = f.read()
    h = unpack_header(buf)
    assert h["magic"] == MAGIC and h["version"] == VERSION, "bad magic/version"
    tb = TensorBlob()
    tb.h = h
    tb.D = h["D"]; tb.n_gid = h["n_gid"]; tb.n_jvc2 = h["n_jvc2"]
    tb.total_rows = h["total_rows"]; tb.nnz = h["nnz"]

    scount = h["strpool_count"]; so = h["strpool_off"]
    offs = np.frombuffer(buf, dtype="<u4", count=scount + 1, offset=so)
    char0 = so + (scount + 1) * 4
    tb.strpool = [buf[char0 + offs[i]:char0 + offs[i + 1]].decode("utf-8") for i in range(scount)]

    tb.gidtab = np.frombuffer(buf, dtype="<i4", count=h["n_gid"] * 8, offset=h["gidtab_off"]).reshape(-1, 8)
    tb.row_base = np.frombuffer(buf, dtype="<i8", count=h["n_gid"] + 1, offset=h["rowbase_off"])
    tb.csr_data = np.frombuffer(buf, dtype="<u4", count=h["nnz"], offset=h["csr_data_off"])
    tb.csr_col = np.frombuffer(buf, dtype="<u4", count=h["nnz"], offset=h["csr_col_off"])
    tb.row_ptr = np.frombuffer(buf, dtype="<i8", count=h["total_rows"] + 1, offset=h["row_ptr_off"])
    tb.supp2d = np.frombuffer(buf, dtype="<f8", count=3 * h["total_rows"], offset=h["supp_off"]).reshape(3, -1)
    tb.pres2d = np.frombuffer(buf, dtype="u1", count=3 * h["total_rows"], offset=h["pres_off"]).reshape(3, -1)
    tb.dvpool = np.frombuffer(buf, dtype="<i4", count=h["n_dv"], offset=h["dvpool_off"])
    tb.dv_names = [tb._S(int(s)) for s in tb.dvpool]

    tb.kmap_key = np.frombuffer(buf, dtype="<u8", count=h["kmap_n"], offset=h["kmap_off"])
    tb.kmap_val = np.frombuffer(buf, dtype="<i4", count=h["kmap_n"],
                                offset=h["kmap_off"] + h["kmap_n"] * 8)
    tb.twomap_key = np.frombuffer(buf, dtype="<u8", count=h["twomap_n"], offset=h["twomap_off"])
    tb.twomap_val = np.frombuffer(buf, dtype="<i4", count=h["twomap_n"],
                                  offset=h["twomap_off"] + h["twomap_n"] * 8)

    tb.twox_dir = np.frombuffer(buf, dtype="<i4", count=h["n_jvc2"] * 4, offset=h["twox_dir_off"]).reshape(-1, 4)
    tb.twox_pool = np.frombuffer(buf, dtype="<f4", count=h["twox_pool_floats"], offset=h["twox_pool_off"])

    tb.gid_rel = [tb._S(int(tb.gidtab[g, 0])) for g in range(tb.n_gid)]
    tb.gid_jv = [tb._S(int(tb.gidtab[g, 1])) for g in range(tb.n_gid)]
    return tb
