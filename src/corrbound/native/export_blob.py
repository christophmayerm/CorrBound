"""Export a benchmark's DuckDB statistics catalog (tables `norms`, `*_mcv`,
`*_histogram` built by the CorrBound statistics pipeline) plus its schema JSON to the
compact, mmap-able blob `stat_index.bin` consumed by statidx.c / cparse.c, and read
it back into a Python StatIndex (round-trip check).

Supports any benchmark schema, TIMESTAMP/DATE MCV values and histogram bounds (stored as
wall-clock epoch seconds), string MCVs, upper-cased table-name bases (DuckDB table
names are case-insensitive, the C lookup is not), and catalog invariant checks.
"""
from __future__ import annotations
import bisect
import struct
import numpy as np
from duckdb import DuckDBPyConnection

from corrbound.native import blob_format as bf
from corrbound.native.stat_index import (
    StatIndex, _Block, _RAW_COLS, _N_RAW, raw_cols_for_p_max, _wall,
)

_ALIGN = 16


def _pad(b: bytes) -> bytes:
    r = (-len(b)) % _ALIGN
    return b + (b"\0" * r)


def _catalog_tables(con: DuckDBPyConnection, suffix: str) -> list[str]:
    return [r[0] for r in con.execute(
        "SELECT table_name FROM information_schema.tables "
        "WHERE table_name LIKE ? AND table_catalog = current_database() ORDER BY table_name",
        [f"%{suffix}"]).fetchall()]


def check_catalog(con: DuckDBPyConnection) -> list[str]:
    """Invariants the blob/C resolver relies on (all hold for STATS and JOBlight)."""
    warn = []
    q = lambda sql: con.execute(sql).fetchone()[0]
    if q("SELECT count(*) FROM norms WHERE aggregator_name='NOPRED' AND pk_relation_name IS NOT NULL"):
        warn.append("NOPRED rows with pk_relation_name set (ignored by the native base-norm lookup)")
    if q("SELECT count(*) FROM (SELECT relation_name, join_var_name, pred_value_id, count(*) c FROM norms "
         "WHERE aggregator_name='NOPRED' GROUP BY ALL HAVING c > 1)"):
        warn.append("duplicate NOPRED pred_value_id within a (relation, join var) block (DuckDB LIMIT 1 tie)")
    if q("SELECT count(*) FROM norms WHERE aggregator_name='NOPRED' AND pred_value_id IS NULL"):
        warn.append("NOPRED rows with NULL pred_value_id")
    if q("SELECT count(*) FROM norms WHERE l1 IS NULL"):
        warn.append("NULL l1 values (most-selective ordering undefined)")
    return warn


def export_blob(con: DuckDBPyConnection, path: str, schema=None) -> dict:
    n_raw = _N_RAW
    row_dt = bf.row_dtype(n_raw)
    have = {r[0] for r in con.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_name = 'norms' "
        "AND table_catalog = current_database()").fetchall()}
    missing = [c for c in _RAW_COLS if c not in have]
    if missing:
        raise ValueError(f"norms table lacks {missing}: the native path needs p_max=10 (l0..l10, l_inf)")
    warnings = check_catalog(con)
    for w in warnings:
        print(f"[export_blob] WARNING: {w}")

    # ---- collect catalog strings ----
    norm_cols = ("relation_name, join_var_name, aggregator_name, pred_col_name, "
                 "pk_relation_name, fk_join_var_name, pk_join_var_name, pred_value_id, "
                 + ", ".join(_RAW_COLS))
    norms = con.execute(f"SELECT {norm_cols} FROM norms").fetchall()

    strset: set[str] = set()
    for r in norms:
        for s in (r[0], r[1], r[3], r[4], r[5], r[6]):
            if s is not None and s != "":
                strset.add(s)

    mcv_tabs = _catalog_tables(con, "_mcv")
    hist_tabs = _catalog_tables(con, "_histogram")
    for tn in mcv_tabs:
        strset.add(tn[:-4].upper())       # base 'REL_COL'
    for tn in hist_tabs:
        strset.add(tn[:-10].upper())

    # ---- VERSION 2: fold every schema table/column name into the strpool so the
    # schema section can reference them by sid (the native parser is then
    # self-contained). Names are UPPERCASE in the JSON, matching the catalog. ----
    relations = schema["relations"] if schema is not None else {}
    fk_pk = schema.get("fk_pk_joins_dict", {}) if schema is not None else {}
    for tbl, cols in relations.items():
        strset.add(tbl)
        for col in cols:
            strset.add(col)
    for fk_tbl, items in fk_pk.items():
        strset.add(fk_tbl)
        for it in items:
            strset.add(it["pk_relation"]); strset.add(it["fk"]); strset.add(it["pk"])

    strpool = sorted(strset)
    sid = {s: i for i, s in enumerate(strpool)}

    def SID(s):
        return sid[s] if (s is not None and s != "") else -1

    # ---- strpool section: u32 offsets[count+1] + char blob ----
    enc = [s.encode("utf-8") for s in strpool]
    offs = np.zeros(len(enc) + 1, dtype="<u4")
    for i, e in enumerate(enc):
        offs[i + 1] = offs[i] + len(e)
    strpool_bytes = offs.tobytes() + b"".join(enc)

    # ---- norms: group into blocks, build rows ----
    groups: dict[tuple[str, str], list] = {}
    for r in norms:
        groups.setdefault((r[0], r[1]), []).append(r)
    block_keys = sorted(groups.keys(), key=lambda k: (SID(k[0]), SID(k[1])))

    rows = np.zeros(len(norms), dtype=row_dt)
    blockdir = np.zeros(len(block_keys), dtype=bf.BLOCKDIR_DT)
    ri = 0
    for bi, key in enumerate(block_keys):
        rs = groups[key]
        blockdir[bi]["rel_sid"] = SID(key[0])
        blockdir[bi]["jv_sid"] = SID(key[1])
        blockdir[bi]["row_start"] = ri
        blockdir[bi]["row_count"] = len(rs)
        for r in rs:
            row = rows[ri]
            row["agg"] = bf.AGG_CODE[r[2]]
            row["pred_col_sid"] = SID(r[3])
            row["pk_rel_sid"] = SID(r[4])
            row["fk_sid"] = SID(r[5])
            row["pk_sid"] = SID(r[6])
            row["pvid"] = bf.I64_NULL if r[7] is None else int(r[7])
            raw = row["raw"]
            for j in range(n_raw):
                v = r[8 + j]
                raw[j] = np.nan if v is None else float(v)
            ri += 1

    # ---- mcv ----
    mcvdir = []
    mcv_int: list = []
    mcv_str: list = []
    mcv_strpool = bytearray()
    for tn in mcv_tabs:
        base = tn[:-4].upper()
        data = con.execute(f'SELECT * FROM "{tn}"').fetchall()   # [mcv_id, value, (freq)]
        vals = [(_wall(row[1]), int(row[0])) for row in data if row[1] is not None]
        is_str = any(isinstance(v, str) for v, _ in vals)
        if is_str:
            entries = sorted(((str(v), m) for v, m in vals), key=lambda x: x[0].encode("utf-8"))
            off0 = len(mcv_str)
            for val, mcvid in entries:
                vb = val.encode("utf-8")
                boff = len(mcv_strpool)
                mcv_strpool += vb
                mcv_str.append((boff, len(vb), mcvid))
            mcvdir.append((SID(base), -1, 1, off0, len(entries)))
        else:
            if any(isinstance(v, float) and v != int(v) for v, _ in vals):
                print(f"[export_blob] WARNING: {tn} has non-integer values; skipped (native lookups miss)")
                continue
            entries = sorted(((int(v), m) for v, m in vals), key=lambda x: x[0])
            off0 = len(mcv_int)
            for val, mcvid in entries:
                mcv_int.append((val, mcvid))
            mcvdir.append((SID(base), -1, 0, off0, len(entries)))

    mcvdir_a = np.array(mcvdir, dtype=bf.MCVDIR_DT) if mcvdir else np.zeros(0, bf.MCVDIR_DT)
    mcv_int_a = np.array(mcv_int, dtype=bf.MCV_INT_DT) if mcv_int else np.zeros(0, bf.MCV_INT_DT)
    mcv_str_a = np.array(mcv_str, dtype=bf.MCV_STR_DT) if mcv_str else np.zeros(0, bf.MCV_STR_DT)

    # ---- histograms ----
    histdir = []
    hist_rows: list = []
    for tn in hist_tabs:
        base = tn[:-10].upper()
        data = con.execute(
            f'SELECT bucket_id, lower_bound, upper_bound FROM "{tn}" ORDER BY bucket_id ASC').fetchall()
        rows_h = [(int(b), _wall(lo), _wall(up)) for (b, lo, up) in data]
        if any(isinstance(x, str) or (isinstance(x, float) and x != int(x))
               for _, lo, up in rows_h for x in (lo, up) if x is not None):
            print(f"[export_blob] WARNING: {tn} has string/fractional bounds; skipped (native range ids miss)")
            continue
        off0 = len(hist_rows)
        for (b, lo, up) in rows_h:
            hist_rows.append((b, 0,
                              bf.I64_NULL if lo is None else int(lo),
                              bf.I64_NULL if up is None else int(up)))
        histdir.append((SID(base), -1, off0, len(rows_h)))
    histdir_a = np.array(histdir, dtype=bf.HISTDIR_DT) if histdir else np.zeros(0, bf.HISTDIR_DT)
    hist_a = np.array(hist_rows, dtype=bf.HIST_DT) if hist_rows else np.zeros(0, bf.HIST_DT)

    # ---- VERSION 2 schema section (RELDIR/RELCOL in JSON order; FKDIR/FKITEM) ----
    reldir = []
    relcol = []
    for tbl, cols in relations.items():       # JSON key order -> index == relation_id
        col_off = len(relcol)
        for col, ctype in cols.items():
            relcol.append((SID(col), bf.TYPE_CODE[ctype]))
        reldir.append((SID(tbl), len(cols), col_off))
    fkdir = []
    fkitem = []
    for fk_tbl, items in fk_pk.items():
        item_off = len(fkitem)
        for it in items:
            fkitem.append((SID(it["pk_relation"]), SID(it["fk"]), SID(it["pk"])))
        fkdir.append((SID(fk_tbl), len(items), item_off))
    reldir_a = np.array(reldir, dtype=bf.RELDIR_DT) if reldir else np.zeros(0, bf.RELDIR_DT)
    relcol_a = np.array(relcol, dtype=bf.RELCOL_DT) if relcol else np.zeros(0, bf.RELCOL_DT)
    fkdir_a = np.array(fkdir, dtype=bf.FKDIR_DT) if fkdir else np.zeros(0, bf.FKDIR_DT)
    fkitem_a = np.array(fkitem, dtype=bf.FKITEM_DT) if fkitem else np.zeros(0, bf.FKITEM_DT)

    # ---- assemble ----
    sections = []
    off = bf.HDR_SIZE
    off += (-off) % _ALIGN

    def place(b: bytes):
        nonlocal off
        start = off
        pb = _pad(b)
        sections.append((start, pb))
        off += len(pb)
        return start

    strpool_off = place(strpool_bytes)
    blockdir_off = place(blockdir.tobytes())
    rows_off = place(rows.tobytes())
    mcvdir_off = place(mcvdir_a.tobytes())
    mcv_int_off = place(mcv_int_a.tobytes())
    mcv_str_off = place(mcv_str_a.tobytes())
    mcv_strpool_off = place(bytes(mcv_strpool))
    histdir_off = place(histdir_a.tobytes())
    hist_off = place(hist_a.tobytes())
    reldir_off = place(reldir_a.tobytes())
    relcol_off = place(relcol_a.tobytes())
    fkdir_off = place(fkdir_a.tobytes())
    fkitem_off = place(fkitem_a.tobytes())

    hdr = dict(
        magic=bf.MAGIC, version=bf.VERSION, p_max=10, n_raw=n_raw,
        strpool_off=strpool_off, strpool_count=len(strpool),
        blockdir_off=blockdir_off, blockdir_count=len(blockdir),
        rows_off=rows_off, rows_count=len(rows), row_stride=row_dt.itemsize,
        mcvdir_off=mcvdir_off, mcvdir_count=len(mcvdir_a),
        mcv_int_off=mcv_int_off, mcv_int_count=len(mcv_int_a),
        mcv_str_off=mcv_str_off, mcv_str_count=len(mcv_str_a),
        mcv_strpool_off=mcv_strpool_off, mcv_strpool_bytes=len(mcv_strpool),
        histdir_off=histdir_off, histdir_count=len(histdir_a),
        hist_off=hist_off, hist_count=len(hist_a),
        reldir_off=reldir_off, reldir_count=len(reldir_a),
        relcol_off=relcol_off, relcol_count=len(relcol_a),
        fkdir_off=fkdir_off, fkdir_count=len(fkdir_a),
        fkitem_off=fkitem_off, fkitem_count=len(fkitem_a),
    )
    with open(path, "wb") as f:
        f.write(bf.pack_header(hdr))
        pos = bf.HDR_SIZE
        for (start, b) in sections:
            f.write(b"\0" * (start - pos))
            f.write(b)
            pos = start + len(b)
    hdr["warnings"] = warnings
    return hdr


# ---------------------------------------------------------------------------
def load_blob(path: str) -> StatIndex:
    """Reconstruct a StatIndex from the blob (proves the byte contract)."""
    with open(path, "rb") as f:
        buf = f.read()
    h = bf.unpack_header(buf)
    assert h["magic"] == bf.MAGIC and h["version"] == bf.VERSION
    n_raw = h["n_raw"]
    row_dt = bf.row_dtype(n_raw)

    # strpool
    scount = h["strpool_count"]
    so = h["strpool_off"]
    offs = np.frombuffer(buf, dtype="<u4", count=scount + 1, offset=so)
    char0 = so + (scount + 1) * 4
    strpool = [buf[char0 + offs[i]:char0 + offs[i + 1]].decode("utf-8") for i in range(scount)]

    def STR(i):
        return "" if i < 0 else strpool[i]

    # the blob header carries its own width (n_raw = p_max + 2)
    idx = StatIndex(con=None, raw_cols=raw_cols_for_p_max(n_raw - 2))

    # norm blocks
    rows = np.frombuffer(buf, dtype=row_dt, count=h["rows_count"], offset=h["rows_off"])
    blockdir = np.frombuffer(buf, dtype=bf.BLOCKDIR_DT, count=h["blockdir_count"], offset=h["blockdir_off"])
    for bd in blockdir:
        s, c = int(bd["row_start"]), int(bd["row_count"])
        sub = rows[s:s + c]
        agg = np.array([bf.AGG_NAME[int(a)] for a in sub["agg"]], dtype=object)
        pred_col = np.array([STR(int(x)) for x in sub["pred_col_sid"]], dtype=object)
        pk_rel = np.array([STR(int(x)) for x in sub["pk_rel_sid"]], dtype=object)
        fk = np.array([STR(int(x)) for x in sub["fk_sid"]], dtype=object)
        pk = np.array([STR(int(x)) for x in sub["pk_sid"]], dtype=object)
        pv = sub["pvid"].astype(np.float64)
        pv[sub["pvid"] == bf.I64_NULL] = np.nan
        raw = np.ascontiguousarray(sub["raw"], dtype=np.float64)
        key = (STR(int(bd["rel_sid"])), STR(int(bd["jv_sid"])))
        idx.norm_blocks[key] = _Block(agg, pred_col, pk_rel, fk, pk, pv, raw)

    # mcv
    mcvdir = np.frombuffer(buf, dtype=bf.MCVDIR_DT, count=h["mcvdir_count"], offset=h["mcvdir_off"])
    mcv_int = np.frombuffer(buf, dtype=bf.MCV_INT_DT, count=h["mcv_int_count"], offset=h["mcv_int_off"])
    mcv_str = np.frombuffer(buf, dtype=bf.MCV_STR_DT, count=h["mcv_str_count"], offset=h["mcv_str_off"])
    msp0 = h["mcv_strpool_off"]
    for md in mcvdir:
        base = STR(int(md["rel_sid"]))
        o, c, typ = int(md["offset"]), int(md["count"]), int(md["typ"])
        m: dict = {}
        if typ == 0:
            for e in mcv_int[o:o + c]:
                m[int(e["value"])] = int(e["mcv_id"])
        else:
            for e in mcv_str[o:o + c]:
                bo, bl = int(e["boff"]), int(e["blen"])
                val = buf[msp0 + bo: msp0 + bo + bl].decode("utf-8")
                m[val] = int(e["mcv_id"])
        idx.mcv[base] = m

    # histograms
    histdir = np.frombuffer(buf, dtype=bf.HISTDIR_DT, count=h["histdir_count"], offset=h["histdir_off"])
    hist = np.frombuffer(buf, dtype=bf.HIST_DT, count=h["hist_count"], offset=h["hist_off"])
    for hd in histdir:
        base = STR(int(hd["rel_sid"]))
        o, c = int(hd["offset"]), int(hd["count"])
        lst = []
        for e in hist[o:o + c]:
            lo = None if int(e["lo"]) == bf.I64_NULL else int(e["lo"])
            up = None if int(e["up"]) == bf.I64_NULL else int(e["up"])
            lst.append((int(e["bucket"]), lo, up))
        idx.hist[base] = lst

    return idx
