"""On-disk binary contract for the native stat index `stat_index.bin`
(mmap-able, little-endian).

This is the exact byte layout statidx.c / cparse.c consume. export_blob.py writes it
from a benchmark's DuckDB statistics catalog; load_blob reconstructs a Python
StatIndex from it (round-trip check).

Value encodings (CorrBound port): integer MCV values / histogram bounds are stored
as int64; TIMESTAMP/DATE MCV values and histogram bounds are stored as their
wall-clock epoch seconds (DuckDB epoch(), i.e. the TIMESTAMP read as UTC), which is
what cparse.c produces for DATE literals (timegm). String MCVs use the mcv_str
section; string histogram bounds are not supported (none exist in STATS/JOBlight).

Layout (all little-endian; sections 8-byte aligned, offsets absolute from file start):

  Header (packed u64 fields, see _HDR):
    magic, version, p_max, n_raw,
    strpool_off, strpool_count,             # catalog strings, sorted
    blockdir_off, blockdir_count,           # BLOCKDIR[]  (rel,jv) -> row range
    rows_off, rows_count, row_stride,       # ROW[]  (grouped by block)
    mcvdir_off, mcvdir_count,               # MCVDIR[] (rel,col,type,offset,count)
    mcv_int_off, mcv_int_count,             # (i64 value, i64 mcv_id) sorted by value
    mcv_str_off, mcv_str_count,             # (u32 boff, u32 blen, i64 mcv_id) sorted by value
    mcv_strpool_off, mcv_strpool_bytes,     # raw utf-8 of mcv string VALUES
    histdir_off, histdir_count,             # HISTDIR[] (rel,col,offset,count)
    hist_off, hist_count                    # (i32 bucket, i32 pad, i64 lo, i64 up)

  strpool: u32 offsets[count+1] then concatenated utf-8; string i = bytes[off[i]:off[i+1]]
  ROW:      agg u8 + 3 pad, pred_col_sid i32, pk_rel_sid i32, fk_sid i32, pk_sid i32,
            pvid i64 (INT64_MIN=null), raw f64[n_raw], pad -> row_stride (128 for n_raw=12)
  null bounds / pvid use INT64_MIN;  null sid = -1;  agg: 0 NOPRED 1 MCV 2 RANGE 3 NONMCV

  SCHEMA section (VERSION >= 2; consumed by the native SQL parser cparse.c so it
  is self-contained, i.e. it needs no schema JSON). All strings are sids into the
  shared, sorted strpool (schema table/column names are added to the strpool):
    RELDIR[]  (rel_sid, n_cols, col_off)  -- one per relation, in schema JSON
              key order, so index == relation_id
    RELCOL[]  (col_sid, type_code)        -- the RELDIR[i].n_cols columns of
              relation i start at RELCOL[RELDIR[i].col_off]; type_code below
    FKDIR[]   (rel_sid, n_items, item_off) -- one per FK relation in
              fk_pk_joins_dict
    FKITEM[]  (pk_rel_sid, fk_sid, pk_sid) -- the FKDIR[i].n_items {pk_relation,
              fk, pk} entries start at FKITEM[FKDIR[i].item_off]
  type_code: 0 int, 1 str, 2 date
"""
from __future__ import annotations
import struct
import numpy as np

MAGIC = 0x53544158  # 'STAX'
VERSION = 2
I64_NULL = np.iinfo(np.int64).min

AGG_CODE = {"NOPRED": 0, "MCV": 1, "RANGE": 2, "NONMCV": 3}
AGG_NAME = {v: k for k, v in AGG_CODE.items()}

# schema column type -> code (matches cparse.c TYPE_INT/TYPE_STR/TYPE_DATE)
TYPE_CODE = {"int": 0, "str": 1, "date": 2}

# header: 23 catalog u64 fields + 8 schema u64 fields (schema appended at END so
# the pre-existing offsets/enum in statidx.c stay valid).
_HDR_FIELDS = [
    "magic", "version", "p_max", "n_raw",
    "strpool_off", "strpool_count",
    "blockdir_off", "blockdir_count",
    "rows_off", "rows_count", "row_stride",
    "mcvdir_off", "mcvdir_count",
    "mcv_int_off", "mcv_int_count",
    "mcv_str_off", "mcv_str_count",
    "mcv_strpool_off", "mcv_strpool_bytes",
    "histdir_off", "histdir_count",
    "hist_off", "hist_count",
    # ---- VERSION 2 schema section (appended) ----
    "reldir_off", "reldir_count",
    "relcol_off", "relcol_count",
    "fkdir_off", "fkdir_count",
    "fkitem_off", "fkitem_count",
]
_HDR_FMT = "<" + "Q" * len(_HDR_FIELDS)
HDR_SIZE = struct.calcsize(_HDR_FMT)


def row_dtype(n_raw: int) -> np.dtype:
    stride = 4 + 16 + 8 + 8 * n_raw          # agg+pad, 4 sids, pvid, raw
    pad = (-stride) % 16                       # pad row to 16-byte multiple (128 @ n_raw=12)
    fields = [("agg", "u1"), ("_p0", "V3"),
              ("pred_col_sid", "<i4"), ("pk_rel_sid", "<i4"),
              ("fk_sid", "<i4"), ("pk_sid", "<i4"),
              ("pvid", "<i8"), ("raw", "<f8", (n_raw,))]
    if pad:
        fields.append(("_p1", "V%d" % pad))
    return np.dtype(fields, align=False)


BLOCKDIR_DT = np.dtype([("rel_sid", "<i4"), ("jv_sid", "<i4"),
                        ("row_start", "<u4"), ("row_count", "<u4")], align=False)
MCVDIR_DT = np.dtype([("rel_sid", "<i4"), ("col_sid", "<i4"),
                      ("typ", "<i4"), ("offset", "<i4"), ("count", "<i4")], align=False)
MCV_INT_DT = np.dtype([("value", "<i8"), ("mcv_id", "<i8")], align=False)
MCV_STR_DT = np.dtype([("boff", "<u4"), ("blen", "<u4"), ("mcv_id", "<i8")], align=False)
HISTDIR_DT = np.dtype([("rel_sid", "<i4"), ("col_sid", "<i4"),
                       ("offset", "<i4"), ("count", "<i4")], align=False)
HIST_DT = np.dtype([("bucket", "<i4"), ("_p", "<i4"), ("lo", "<i8"), ("up", "<i8")], align=False)

# ---- VERSION 2 schema section record layouts ----
RELDIR_DT = np.dtype([("rel_sid", "<i4"), ("n_cols", "<i4"), ("col_off", "<i4")], align=False)
RELCOL_DT = np.dtype([("col_sid", "<i4"), ("type_code", "<i4")], align=False)
FKDIR_DT = np.dtype([("rel_sid", "<i4"), ("n_items", "<i4"), ("item_off", "<i4")], align=False)
FKITEM_DT = np.dtype([("pk_rel_sid", "<i4"), ("fk_sid", "<i4"), ("pk_sid", "<i4")], align=False)


def pack_header(vals: dict) -> bytes:
    return struct.pack(_HDR_FMT, *[vals[f] for f in _HDR_FIELDS])


def unpack_header(buf) -> dict:
    vals = struct.unpack_from(_HDR_FMT, buf, 0)
    return dict(zip(_HDR_FIELDS, vals))
