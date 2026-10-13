#!/usr/bin/env python3
"""Generate the paper's LaTeX tables (Table 1-3) from results/paper or results/reproduced.

    python scripts/make_tables.py --source reproduced    # tables/table{1,2,3}_*.tex (+ *_vs_paper.tex)
    python scripts/make_tables.py --source paper         # tables/paper/table{1,2,3}_*.tex (+ *_vs_paper.tex)

Written files (booktabs, each a `table` float that can be \\input into a document):
    <out>[/paper]/table1_estimation_time.tex      Table 1  estimation time (ms)
    <out>[/paper]/table2_precompute_space.tex     Table 2  precompute time (s) / extra space (MB)
    <out>[/paper]/table3_q68_plans.tex            Table 3  JOBlight-Q68 plans and execution times
    ... and the same names with suffix _vs_paper: every cell is 'value (paper value)'.
    <out>/preview.tex (+ preview.pdf)            wrapper that \\input's every table that exists

Cell provenance marks:
    (none)  value computed from the --source result files
    *       --source reproduced, but the file was missing there: value from results/paper
    dagger  value as printed in the paper (results/paper/paper_numbers.json).
A caption note flags a partial run (e.g. --quick: timings over a few queries only).
Competitor rows (SafeBound, UCISketch, FactorJoin, BayesCard, DeepDB) are always the paper's numbers.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plot_style as ps  # noqa: E402

ps.set_env()

BENCHES = ("joblight", "stats")
T1_ROWS = ["lpbound", "safebound", "corrbound_d", "corrbound_s", "corrbound_e", "ucisketch", "factorjoin", "bayescard", "deepdb"]
T2_ROWS = T1_ROWS
COMPETITORS = {"safebound", "ucisketch", "factorjoin", "bayescard", "deepdb"}
MARK = {"measured": "", "fallback": "*", "pdf": "\u2020", "missing": "", "competitor": ""}
TEX_MARK = {"measured": "", "fallback": "$^{*}$", "pdf": "$^{\\dagger}$", "missing": "", "competitor": ""}


@dataclass
class Val:
    v: float | None
    origin: str = "measured"  # measured | fallback | pdf | missing
    src: str | None = None  # file or key it came from
    digits: int | None = 2  # None = print like the paper (%g)
    n: int | None = None  # number of queries behind a timing value (if known)
    from_paper_dir: bool = False  # read from a results/paper file

    def text(self, tex: bool = False) -> str:
        if self.v is None:
            return "--" if tex else "-"
        s = fmt_num(self.v, self.digits)
        return s + (TEX_MARK if tex else MARK)[self.origin]


def fmt_num(v: float, digits: int | None) -> str:
    if digits is None:  # print like the paper: keep the JSON's own precision (13.0 stays 13.0, 626 stays 626)
        if isinstance(v, int):
            return f"{v:,}"
        r = repr(float(v))
        dec = len(r.split(".")[1]) if "." in r and "e" not in r else 2
        return f"{v:,.{dec}f}"
    if abs(v) >= 1000:
        return f"{v:,.{max(0, min(digits, 1))}f}"
    return f"{v:.{digits}f}"


def origin_of(o: str) -> str:
    return {"reproduced": "measured", "paper": "measured", "paper-fallback": "fallback"}.get(o, "missing")


def pdf_val(v, digits=None, origin="pdf") -> Val:
    if v is None:
        return Val(None, "missing")
    return Val(v, origin, "paper_numbers.json", digits)


# ----------------------------------------------------------------------------
# Table 1
# ----------------------------------------------------------------------------


def _summary_lp_ms(summary: dict | None, variant: str) -> float | None:
    if not isinstance(summary, dict):
        return None
    entry = summary.get(variant)
    if entry is None:
        for k, v in summary.items():
            if isinstance(k, str) and k.startswith(variant) and isinstance(v, dict):
                entry = v
                break
    if not isinstance(entry, dict):
        return None
    v, _ = ps.first_number(entry, ["lp_ms_mean_over_queries", "lp_ms_mean", "lp_ms", "lp_parallel_ms_mean", "mean_ms"])
    return v


def gip_file(est: str, bench: str) -> list[str]:
    d = f"accuracy_acyclic/{bench}"
    if est == "corrbound_d":
        return [f"{d}/gip_time_corrbound_d_{bench}_R{ps.FIG1_R[bench]}.json"]
    if est == "corrbound_s":
        return [f"{d}/gip_time_corrbound_s_{bench}_r5_c{ps.SKETCH_COLS[bench]}.json"]
    if est == "corrbound_e":
        return [f"{d}/gip_time_corrbound_e_{bench}.json", f"{d}/gip_time_corrbound_d_{bench}_R{ps.R_EXACT}.json"]
    raise ValueError(est)


def _n_queries(p: Path, est: str | None = None) -> int | None:
    """Number of queries behind a timing file: gip_time_*.json or an entry of summary_<bench>.json."""
    try:
        d = ps.load_json(p)
    except (OSError, ValueError):
        return None
    if isinstance(d, dict) and est and isinstance(d.get(est), dict):
        d = d[est]
    if isinstance(d, dict):
        if isinstance(d.get("n_queries"), int):
            return d["n_queries"]
        if isinstance(d.get("per_query_seconds"), list):
            return len(d["per_query_seconds"])
    if isinstance(d, list):
        return len(d)
    return None


def value(res: ps.Resolver, item: str, what: str, relpaths, extract, pdf=None, digits=2, n_of=None) -> Val:
    """Value from --results-dir, else results/paper file (*), else the value as printed in the paper (dagger).

    n_of(path) -> number of queries behind the value (partial-run note)."""
    v, o, p = ps.resolve_value(res, relpaths, extract)
    if v is not None:
        from_paper = ps.is_under(p, res.paper_dir)
        if from_paper and isinstance(pdf, (int, float)) and pdf and abs(float(v) / pdf - 1) > 0.01:
            res.record(item, what, p, "pdf", note=f"paper PDF {pdf}")
            return pdf_val(pdf)
        res.record(item, what, p, o, note=f"{v:.4g}")
        return Val(float(v), origin_of(o), ps.rel(p), digits, n=n_of(p) if n_of else None, from_paper_dir=from_paper)
    res.record(item, what, None, "pdf" if pdf is not None else "missing", note=(f"paper PDF {pdf}" if pdf is not None else None))
    return pdf_val(pdf)


def space_value(res: ps.Resolver, item: str, what: str, relpath: str, R: int, pdf) -> tuple[Val, str | None]:
    """CorrBound-d/-e space (MB = 2^20 bytes). From results/paper: the value as printed in the paper (paper_reported_mb, dagger);
    returns (Val, None)."""
    def extract(f):
        v, key = ps.corrbound_d_space_mib(ps.load_json(f), R, prefer_paper=ps.is_under(f, res.paper_dir))
        return None if v is None else (v, key)
    got, o, p = ps.resolve_value(res, relpath, extract)
    if got is None:
        res.record(item, what, None, "pdf" if pdf is not None else "missing", note=(f"paper PDF {pdf}" if pdf is not None else None))
        return pdf_val(pdf), None
    v, key = got
    if key == "paper_reported_mb":
        res.record(item, what, p, o, note=f"{v:.4g} (paper_reported_mb)")
        return Val(float(v), "pdf", ps.rel(p), 2, from_paper_dir=True), None
    res.record(item, what, p, o, note=f"{v:.4g}")
    return Val(float(v), origin_of(o), ps.rel(p), 2, from_paper_dir=ps.is_under(p, res.paper_dir)), None


def _gip_method(res: ps.Resolver, src: str) -> str | None:
    """Short description of how a gip_time_*.json was timed (its 'implementation', 'threads', 'n_best')."""
    try:
        d = ps.load_json(ps.REPO / src if not Path(src).is_absolute() else Path(src))
    except (OSError, ValueError):
        return None
    if not isinstance(d, dict) or not d.get("implementation"):
        return None
    impl = str(d["implementation"])
    what = ("native C kernels" if impl.startswith("native") else "NumPy batch kernel" if impl.startswith("NumPy")
            else "Python implementation")
    th, nb = d.get("threads"), d.get("n_best")
    if th:
        what += f", {th} thread{'s' if th != 1 else ''}"
    if nb:
        what += f", best of {nb} warm calls per query"
    return what


def collect_table1(res: ps.Resolver, pn: dict) -> dict:
    """{'cells': {est: {bench: Val | (gip Val, lp Val)}}, 'paper': {est: {bench: paper number}}}."""
    t1 = pn.get("table1_estimation_time_ms", {})
    out: dict = {"cells": {}, "paper": {}, "rdir": ps.rel(res.repro_dir), "notes": [], "partial": [], "gip_methods": {}}
    for bench in BENCHES:
        L = ps.BENCH_LABEL[bench]
        summ = f"estimation_time/{bench}/summary_{bench}.json"
        for est in T1_ROWS:
            paper = t1.get(est, {}).get(bench) if isinstance(t1.get(est), dict) else None
            out["paper"].setdefault(est, {})[bench] = paper
            if est in COMPETITORS:
                out["cells"].setdefault(est, {})[bench] = pdf_val(paper, origin="competitor")
                continue
            p_lp = paper.get("lp") if isinstance(paper, dict) else paper
            lp = value(res, "table1", f"{L} {ps.LABELS[est]} LP ms", summ, lambda p, e=est: _summary_lp_ms(ps.load_json(p), e), p_lp,
                       n_of=lambda p, e=est: _n_queries(p, e))
            if lp.n is not None and lp.origin == "measured" and not lp.from_paper_dir and lp.n < ps.N_QUERIES[bench]:
                out["partial"].append(f"{L} {ps.LABELS[est]} LP n={lp.n}")
            if est == "lpbound":
                out["cells"].setdefault(est, {})[bench] = lp
                continue
            p_gip = paper.get("gip") if isinstance(paper, dict) else None
            def gip_extract(p, e=est):  # gip_time_*.json, else the gip_ms field of the LP summary
                if p.name.startswith("gip_time_"):
                    return ps.gip_mean_ms(p)
                return ps.first_number(ps.load_json(p).get(e) or {}, ["gip_ms"])[0]
            gip = value(res, "table1", f"{L} {ps.LABELS[est]} GIP ms", gip_file(est, bench) + [summ], gip_extract, p_gip,
                        n_of=lambda p, e=est: _n_queries(p, e) if p.name.startswith("summary_") else _n_queries(p))
            if gip.n is not None and gip.origin == "measured" and not gip.from_paper_dir and gip.n < ps.N_QUERIES[bench]:
                out["partial"].append(f"{L} {ps.LABELS[est]} GIP n={gip.n}")
            if gip.origin == "measured" and gip.src and gip.src.endswith(".json"):
                out["gip_methods"].setdefault(est, _gip_method(res, gip.src))
            out["cells"].setdefault(est, {})[bench] = (gip, lp)
            reused, _, _ = ps.resolve_value(res, summ, lambda p, e=est: (ps.load_json(p).get(e) or {}).get("reused_from"))
            if reused and lp.origin in ("measured", "fallback"):
                out["notes"].append(f"{L}: the {ps.LABELS[est]} LP cell shows the {ps.LABELS.get(reused, reused)} LP time; "
                                    f"its own LPs (no join-correlation rows, only 2-/3-way sketch rows) are timed with "
                                    f"--with-sketches (variant corrbound_s of export_lps.py and run_lp_timing.py).")
    return out


def t1_cell(c, tex=True) -> str:
    if isinstance(c, tuple):
        g, l = c
        return f"{g.text(tex)} + {l.text(tex)}"
    return c.text(tex)


def t1_paper_cell(p) -> str:
    if p is None:
        return "--"
    if isinstance(p, dict):
        return f"{fmt_num(p['gip'], None)} + {fmt_num(p['lp'], None)}"
    return fmt_num(p, None)


def render_table1(t1: dict, source: str, vs_paper: bool) -> str:
    lines = [r"\begin{tabular}{lll}" if vs_paper else r"\begin{tabular}{lrr}", r"\toprule",
             r"Estimator & JOBlight & STATS \\", r"\midrule"]
    for est in T1_ROWS:
        cells = []
        for b in BENCHES:
            c = t1["cells"][est][b]
            s = t1_cell(c)
            if vs_paper:
                s = f"{s} ({t1_paper_cell(t1['paper'][est][b])})"
            cells.append(s)
        lines.append(f"{ps.LABELS[est]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    meth = {e: m for e, m in (t1.get("gip_methods") or {}).items() if m}
    if meth:
        groups: dict = {}
        for e, m in meth.items():
            if m:
                groups.setdefault(m, []).append(ps.LABELS[e])
        gip_txt = ("GIP = time of the generalized inner products only (kernel time; parsing, statistics lookup and "
                   "result assembly excluded; " + "; ".join(f"{'/'.join(v)}: {m}" for m, v in groups.items()) + ")")
    elif source == "paper":
        gip_txt = "GIP = time of the generalized inner products, as measured for the paper"
    else:
        gip_txt = "GIP = time of the generalized inner products"
    lp_txt = ("LpBound: the values printed in the paper." if source == "paper"
              else "LpBound: build and solve of its LPs with the same runner.")
    cap = ("Wall-clock time (ms) to estimate a query and all its connected subqueries, averaged over the queries. "
           f"CorrBound variants: GIP + LP. {gip_txt}; LP = build and solve of the LPs of all subqueries of a query in "
           f"parallel (C++ HiGHS runner). {lp_txt} SafeBound, UCISketch, FactorJoin, BayesCard, DeepDB: numbers of "
           "the paper (not re-run).")
    if t1.get("notes"):
        cap += " " + " ".join(n.replace("_", "\\_") for n in t1["notes"])
    if t1.get("partial"):
        cap += (r" \textbf{Partial run} (" + t1["rdir"].replace("_", "\\_") + "): " + ", ".join(t1["partial"])
                + " queries only (the paper's numbers are means over all queries).")
    if vs_paper:
        cap += " Each cell: this run (paper)."
    return _wrap(lines, cap, "tab:estimation-time" + ("-vs-paper" if vs_paper else ""), source, rdir=t1.get("rdir"))


# ----------------------------------------------------------------------------
# Table 2
# ----------------------------------------------------------------------------


def _stat_parts(st: dict | None) -> dict:
    """lp-norm / corr-norm / wall seconds from a statistics_time.json of unknown exact layout."""
    out = {"lpnorm": None, "corr": None, "wall": None}
    if not isinstance(st, dict):
        return out
    flat = {}

    def walk(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, f"{prefix}{k}.")
            elif isinstance(v, (int, float)) and not isinstance(v, bool):
                flat[f"{prefix}{k}".lower()] = float(v)

    walk(st)
    for k, v in flat.items():
        if "load" in k:
            continue
        if "corr" in k and out["corr"] is None:
            out["corr"] = v
        elif ("lp" in k and "norm" in k or "lpnorm" in k or k.startswith("lpbound")) and out["lpnorm"] is None:
            out["lpnorm"] = v
        elif any(w in k for w in ("wall", "total", "seconds", "time_s")) and out["wall"] is None:
            out["wall"] = v
    return out


def _tensor_precompute(tt: dict | None, est: str, R: int) -> float | None:
    """Table 2 CorrBound-d/-e time from tensor_time.json: the work on the extracted degree vectors,
    corrbound_d_precompute_s[R] (corrbound_e_precompute_s for CorrBound-e) = k-way decomposition(R)
    + 2-way SVD factorization. The DuckDB degree-vector extraction (duckdb_extraction_s), the pickle
    writes and the end-to-end totals (total_s_R<R>) are informational and never used here."""
    if not isinstance(tt, dict):
        return None
    if est == "corrbound_e" and isinstance(tt.get("corrbound_e_precompute_s"), (int, float)):
        return float(tt["corrbound_e_precompute_s"])
    v = ps.deep_get(tt, "corrbound_d_precompute_s", R)
    if isinstance(v, (int, float)):
        return float(v)
    # files written before these keys existed: the same sum from the raw keys
    d = ps.deep_get(tt, "decomposition_s", R)
    f = tt.get("svd_factorization_s", ps.deep_get(tt, "svd_parts_s", "factorization_s"))
    if isinstance(d, (int, float)) and isinstance(f, (int, float)):
        return float(d + f)
    return None


def collect_table2(res: ps.Resolver, pn: dict) -> dict:
    t2 = pn.get("table2_precompute", {})
    out: dict = {"cells": {}, "paper": {}, "notes": [], "rdir": ps.rel(res.repro_dir)}
    cols = ("joblight", "stats", "sm")
    for est in T2_ROWS:
        for b in cols:
            pv = t2.get(est, {}).get(b) if isinstance(t2.get(est), dict) else None
            out["paper"].setdefault(est, {})[b] = pv
            o = "competitor" if est in COMPETITORS else "pdf"
            out["cells"].setdefault(est, {})[b] = (pdf_val(pv[0] if pv else None, origin=o), pdf_val(pv[1] if pv else None, origin=o))

    def pdf(est, b, i):
        pv = out["paper"][est][b]
        return pv[i] if pv else None

    for b in BENCHES:
        L = ps.BENCH_LABEL[b]
        pre = f"precompute/{b}"
        lpt = value(res, "table2", f"{L} LpBound stats time", f"{pre}/statistics_time.json",
                    lambda p: _stat_parts(ps.load_json(p))["lpnorm"], pdf("lpbound", b, 0))
        out["cells"]["lpbound"][b] = (lpt, out["cells"]["lpbound"][b][1])
        corr, _, _ = ps.resolve_value(res, f"{pre}/statistics_time.json", lambda p: _stat_parts(ps.load_json(p))["corr"])
        if corr is not None:
            out["notes"].append(f"{L}: join-correlation-norm statistics took {corr:.1f} s (not included above).")
        for est, R in (("corrbound_d", ps.FIG1_R[b]), ("corrbound_e", ps.R_EXACT)):
            t = value(res, "table2", f"{L} {ps.LABELS[est]} time (R={R})", f"{pre}/tensor_time.json",
                      lambda p, R=R, est=est: _tensor_precompute(ps.load_json(p), est, R), pdf(est, b, 0))
            s, _ = space_value(res, "table2", f"{L} {ps.LABELS[est]} space (R={R})", f"{pre}/sizes.json", R, pdf(est, b, 1))
            out["cells"][est][b] = (t, s)
        c = ps.SKETCH_COLS[b]
        t = value(res, "table2", f"{L} CorrBound-s time", f"{pre}/sketch_time_r5_c{c}.json",
                  lambda p: ps.first_number(ps.load_json(p), ["sketch_hash_sketches_generation", "sketch_time_s", "wall_s", "total_s", "seconds"])[0],
                  pdf("corrbound_s", b, 0))
        s = value(res, "table2", f"{L} CorrBound-s space", f"{pre}/sketch_sizes_r5_c{c}.json",
                  lambda p: ps.first_number(ps.load_json(p), ["sketch_size", "sketch_size_mb", "mb", "size_mb"])[0], pdf("corrbound_s", b, 1))
        out["cells"]["corrbound_s"][b] = (t, s)
    # SM (cyclic): all CorrBound variants share the same (uncompressed) statistics
    st, sz = "precompute/sm/statistics_time.json", "precompute/sm/sizes.json"
    cb_t = value(res, "table2", "SM CorrBound time", st, lambda p: ps.first_number(ps.load_json(p), [
        "corrbound_s", "corrbound_total_s", "corrbound.total_s", "total_s", "wall_s", "seconds", "time_s"])[0], pdf("corrbound_d", "sm", 0))
    cb_s = value(res, "table2", "SM CorrBound space", sz, lambda p: ps.first_number(ps.load_json(p), [
        "corrbound_mb", "corrbound_mib", "corrbound.mb", "total_mb", "mb", "size_mb"])[0], pdf("corrbound_d", "sm", 1))
    for est in ("corrbound_d", "corrbound_s", "corrbound_e"):
        out["cells"][est]["sm"] = (cb_t, cb_s)
    lp_t = value(res, "table2", "SM LpBound time", st, lambda p: ps.first_number(ps.load_json(p), [
        "lpbound_s", "lpbound_total_s", "lpbound.total_s", "lpnorm_s"])[0], pdf("lpbound", "sm", 0))
    lp_s = value(res, "table2", "SM LpBound space", sz, lambda p: ps.first_number(ps.load_json(p), [
        "lpbound_mb", "lpbound_mib", "lpbound.mb"])[0], pdf("lpbound", "sm", 1))
    out["cells"]["lpbound"]["sm"] = (lp_t, lp_s)
    if res.source == "reproduced":
        _table2_partial_note(res, out, st)
    return out


def _table2_partial_note(res: ps.Resolver, out: dict, sm_stats_rel: str) -> None:
    """--source reproduced: name the cells this run measured when it did not measure all of them (e.g. --quick),
    and flag an SM time that comes from fewer timed passes than the full run's 3."""
    measured, expected = [], 0
    labels = {"joblight": "JOBlight", "stats": "STATS", "sm": "SM"}
    for est in T2_ROWS:
        if est in COMPETITORS:
            continue
        for b in ("joblight", "stats", "sm"):
            if b == "sm" and est in ("corrbound_s", "corrbound_e"):
                continue  # same cell as CorrBound-d
            for i, what in enumerate(("time", "space")):
                if est == "lpbound" and b != "sm" and what == "space":
                    continue  # never re-measured (dagger in every run)
                expected += 1
                v = out["cells"][est][b][i]
                if v.origin == "measured" and not v.from_paper_dir:
                    name = "CorrBound" if b == "sm" and est != "lpbound" else ps.LABELS[est]
                    measured.append(f"{labels[b]} {name} {what}")
    notes = []
    if measured and len(measured) < expected:
        notes.append(r"\textbf{Partial run} (" + ps.rel(res.repro_dir) + "): only these cells were measured by this run: "
                     + ", ".join(measured) + r"; the other LpBound/CorrBound cells are not from this run ($^{*}$ or $^{\dagger}$).")
    p = res.repro_dir / sm_stats_rel
    if p.exists():
        try:
            runs = ps.load_json(p).get("runs_s")
        except (OSError, ValueError, AttributeError):
            runs = None
        if isinstance(runs, list) and 0 < len(runs) < 3:
            notes.append(f"SM times from {len(runs)} timed pass{'es' if len(runs) > 1 else ''} (the full run reports the median of 3).")
    out["partial"] = notes


def render_table2(t2: dict, source: str, vs_paper: bool) -> str:
    cols = ("joblight", "stats", "sm")
    spec = "l" + ("ll" if vs_paper else "rr") * 3
    lines = [rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
             r"Estimator & \multicolumn{2}{c}{JOBlight} & \multicolumn{2}{c}{STATS} & \multicolumn{2}{c}{SM} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r" & Time & Space & Time & Space & Time & Space \\", r"\midrule"]
    for est in T2_ROWS:
        cells = []
        for b in cols:
            t, s = t2["cells"][est][b]
            pv = t2["paper"][est][b]
            for i, v in enumerate((t, s)):
                txt = v.text(True)
                if vs_paper:
                    txt += f" ({fmt_num(pv[i], None) if pv else '--'})"
                cells.append(txt)
        lines.append(f"{ps.LABELS[est]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cap = ("Precompute time (s) and extra space (MB) for statistics. CorrBound-d: tensor rank 250k (15k), CorrBound-s: "
           "5x4096 (5x512) sketches for JOBlight (STATS); CorrBound-e: all degree vectors (rank 9M). CorrBound-d/-e time = "
           "processing of the extracted degree vectors: greedy rank truncation with the H\\\"older supplements + 2-way SVD "
           "(tensor\\_time.json; the DuckDB degree-vector extraction is not included); space = k-way pickle + two-way "
           "SVD pickle (MB = $2^{20}$ bytes). LpBound time = lp-norm statistics build with DuckDB. Competitors: "
           "numbers of the paper (not re-run).")
    if t2.get("notes"):
        cap += " " + " ".join(n.replace("_", "\\_") for n in t2["notes"])
    if t2.get("partial"):
        cap += " " + " ".join(n.replace("_", "\\_") for n in t2["partial"])
    if vs_paper:
        cap += " Each cell: this run (paper)."
    return _wrap(lines, cap, "tab:precompute" + ("-vs-paper" if vs_paper else ""), source, small=True, rdir=t2.get("rdir"))


# ----------------------------------------------------------------------------
# Table 3
# ----------------------------------------------------------------------------


def _norm_parallel(v) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v > 0
    if isinstance(v, str):
        return v.strip().lower() in ("on", "true", "yes", "parallel", "1")
    return None


def _join(v, sep) -> str:
    if isinstance(v, (list, tuple)):
        return sep.join(str(x) for x in v)
    return "" if v is None else str(v)


def normalize_q68(d) -> list[dict]:
    """Accept a list of row dicts, {'rows'|'plans': [...]}, or {estimator: {off|on: {...}}}."""
    rows = []
    if isinstance(d, dict):
        for key in ("rows", "plans", "results", "q68"):
            if isinstance(d.get(key), list):
                d = d[key]
                break
    if isinstance(d, dict):
        for est, v in d.items():
            if isinstance(v, dict):
                for pk, r in v.items():
                    if isinstance(r, dict):
                        rows.append({"estimator": est, "parallel": _norm_parallel(pk.replace("parallel_", "")), **r})
            elif isinstance(v, list):
                rows += [{"estimator": est, **r} for r in v if isinstance(r, dict)]
    elif isinstance(d, list):
        rows = [r for r in d if isinstance(r, dict)]
    out = []
    for r in rows:
        est = str(r.get("estimator") or r.get("method") or r.get("name") or "?").lower()
        par = _norm_parallel(r.get("parallel", r.get("parallelism", r.get("paral"))))
        t, _ = ps.first_number(r, ["time_s", "execution_time_s", "exec_time_s", "runtime_s", "time", "runtime"])
        if t is None:
            ms, _ = ps.first_number(r, ["execution_time_ms", "exec_time_ms", "time_ms", "runtime_ms"])
            t = ms / 1000.0 if ms is not None else None
        out.append({
            "estimator": est,
            "parallel": par,
            "join_order": _join(r.get("join_order"), ","),
            "join_operators": _join(r.get("join_operators", r.get("operators", r.get("join_ops"))), ", "),
            "time_s": t,
        })
    order = {"truecardinality": 0, "truecard": 0, "corrbound_d": 1, "lpbound": 2, "postgres": 3}
    out.sort(key=lambda r: (bool(r["parallel"]), order.get(r["estimator"], 9)))
    return out


def collect_table3(res: ps.Resolver) -> dict:
    p, o = res.find("evaluation_time/joblight/q68_plans.json", fallback=True)
    paper_rows = [dict(r) for r in ps.PAPER_TABLE3]
    if p is not None:
        raw = ps.load_json(p)
        rows = normalize_q68(raw)
        res.record("table3", "Q68 plans", p, o, n=len(rows))
        server = ps.deep_get(raw, "server", "server_version") if isinstance(raw, dict) else None
        return {"rows": rows, "origin": origin_of(o), "paper": paper_rows, "file": ps.rel(p), "server": server,
                "rdir": ps.rel(res.repro_dir)}
    if res.source == "paper":
        res.record("table3", "Q68 plans", None, "pdf", note="rows as printed in the paper")
        return {"rows": [dict(r, origin="pdf") for r in paper_rows], "origin": "pdf", "paper": paper_rows, "file": None,
                "rdir": ps.rel(res.repro_dir)}
    res.record("table3", "Q68 plans", None, "missing", note="run scripts/run_postgres_evaluation.py (optional Postgres experiment)")
    return {"rows": [], "origin": "missing", "paper": paper_rows, "file": None, "rdir": ps.rel(res.repro_dir)}


def _tt(s: str) -> str:
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def render_table3(t3: dict, source: str, vs_paper: bool) -> str:
    lab = {"truecardinality": "TrueCard", "truecard": "TrueCard", **ps.LABELS}
    mark = TEX_MARK.get(t3["origin"], "")
    head = r"Estimator & Paral. & Join order & Join operators & Time (s)" + (r" & Paper plan \\" if vs_paper else r" \\")
    lines = [r"\begin{tabular}{llllr" + ("l" if vs_paper else "") + "}", r"\toprule", head, r"\midrule"]
    paper_idx = {(r["estimator"], r["parallel"]): r for r in t3["paper"]}
    if not t3["rows"]:
        n = 6 if vs_paper else 5
        lines.append(rf"\multicolumn{{{n}}}{{l}}{{run the optional Postgres experiment (docs/POSTGRES.md)}} \\")
        if vs_paper:
            lines.append(r"\midrule")
            for r in t3["paper"]:
                lines.append(f"{lab.get(r['estimator'], r['estimator'])} & {'on' if r['parallel'] else 'off'} & -- & -- & -- ({r['time_s']:.3f}) & "
                             f"{_tt(r['join_order'])}: {r['join_operators']} \\\\")
    else:
        prev = None
        for r in t3["rows"]:
            if prev is not None and r["parallel"] != prev:
                lines.append(r"\midrule")
            prev = r["parallel"]
            t = "--" if r["time_s"] is None else f"{r['time_s']:.3f}{mark}"
            est = r["estimator"]
            cells = [lab.get(est, est), "on" if r["parallel"] else ("off" if r["parallel"] is not None else "?"),
                     _tt(r["join_order"]), r["join_operators"], t]
            if vs_paper:
                pr = paper_idx.get(("truecardinality" if est == "truecard" else est, r["parallel"]))
                if pr:
                    cells[4] += f" ({pr['time_s']:.3f})"
                    same = pr["join_order"].replace(" ", "") == r["join_order"].replace(" ", "") and \
                        pr["join_operators"].replace(" ", "") == r["join_operators"].replace(" ", "")
                    cells.append("same" if same else f"{_tt(pr['join_order'])}: {pr['join_operators']}")
                else:
                    cells.append("--")
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    cap = ("Query plans and execution times for JOBlight-Q68 under different cardinality estimators (injected via "
           "pg\\_hint\\_plan). NL = nested loops join; (p)HASH(x) = (parallel) hash join building the hash table on x.")
    if t3["origin"] == "pdf":
        cap += r" $^{\dagger}$Rows as printed in the paper."
    if t3.get("server"):
        cap += f" This run: PostgreSQL {t3['server']} (paper: PostgreSQL 13.14)."
    if vs_paper:
        cap += " Time column: this run (paper)."
    return _wrap(lines, cap, "tab:q68" + ("-vs-paper" if vs_paper else ""), source, small=True, rdir=t3.get("rdir"))


# ----------------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------------


def _wrap(lines: list[str], caption: str, label: str, source: str, small: bool = False, rdir: str | None = None) -> str:
    stamp = _dt.datetime.now().isoformat(timespec="seconds")
    rdir = (rdir or "results/reproduced").replace("_", "\\_")
    marks = (rf" Marks: $^{{*}}$ value from results/paper (no file in {rdir}); " if source == "reproduced" else " Marks: ")
    marks += r"$^{\dagger}$ value as printed in the paper."
    body = [f"% generated by scripts/make_tables.py --source {source} ({stamp}); do not edit by hand",
            r"\begin{table}[ht]", r"\centering", r"\small" if not small else r"\footnotesize", *lines,
            r"\caption{" + caption + marks + "}", rf"\label{{{label}{'-paper' if source == 'paper' else ''}}}", r"\end{table}", ""]
    return "\n".join(body)


PREVIEW = r"""%% generated by scripts/make_tables.py: compiles every generated table that exists
\documentclass{article}
\usepackage[margin=1.5cm,landscape]{geometry}
\usepackage{booktabs}
\usepackage{array}
\usepackage{amssymb}
\usepackage{xcolor}
\usepackage{graphicx}
\begin{document}
\section*{Tables from %s}
%s
\clearpage
\section*{Tables from results/paper}
%s
\end{document}
"""


def write_preview(out_root: Path, include_optimized: bool = True, label: str = "results/reproduced") -> Path:
    """<out_root>/preview.tex: the tables in <out_root> (from `label`) and the paper tables. The paper tables are
    in <out_root>/paper/ if that exists (--source paper --out <out_root>), else in tables/paper/ (the default)."""
    names = ["table1_estimation_time", "table2_precompute_space", "table3_q68_plans"]
    def block(prefix, extra=()):
        items = [f"{prefix}{n}{s}.tex" for n in names for s in ("", "_vs_paper")] + list(extra)
        return "\n".join(rf"\IfFileExists{{{f}}}{{\input{{{f}}}\clearpage}}{{\noindent (missing: \texttt{{{f.replace('_', chr(92) + '_')}}})\par}}"
                         for f in items)
    paper_tables = out_root / "paper"
    if not paper_tables.is_dir():
        paper_tables = ps.REPO / "tables" / "paper"
    paper_prefix = os.path.relpath(paper_tables, out_root).replace(os.sep, "/") + "/"
    p = out_root / "preview.tex"
    text = PREVIEW % (label.replace("_", "\\_"), block("", ["table_optimized_vs_paper.tex"] if include_optimized else []),
                      block(paper_prefix))
    if not any((out_root / f"{n}.tex").exists() for n in names):
        # e.g. --source paper on a fresh clone: no reproduced tables, so no section of '(missing: ...)' lines
        text = re.sub(r"\\section\*\{Tables from [^}]*\}\n.*?\\clearpage\n", "", text, count=1, flags=re.S)
    p.write_text(text)
    return p


def compile_preview(out_root: Path) -> tuple[bool | None, str]:
    exe = shutil.which("pdflatex")
    if not exe:
        return None, "pdflatex not found on PATH, preview not compiled (the .tex tables are written)"
    with tempfile.TemporaryDirectory() as tmp:
        r = subprocess.run([exe, "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={tmp}", "preview.tex"],
                           cwd=out_root, capture_output=True, text=True, timeout=300)
        pdf = Path(tmp) / "preview.pdf"
        if r.returncode != 0 or not pdf.exists():
            log = (Path(tmp) / "preview.log")
            tail = log.read_text(errors="replace").splitlines()[-25:] if log.exists() else r.stdout.splitlines()[-25:]
            return False, "\n".join(tail)
        shutil.copy(pdf, out_root / "preview.pdf")
    return True, ps.rel(out_root / "preview.pdf")


def build_all(res: ps.Resolver, paper_dir) -> dict:
    pn = ps.paper_numbers(paper_dir)
    return {"table1": collect_table1(res, pn), "table2": collect_table2(res, pn), "table3": collect_table3(res)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["paper", "reproduced"], default="reproduced")
    ap.add_argument("--results-dir", default=str(ps.REPRO_DIR_DEFAULT), help="reproduced results (default: results/reproduced)")
    ap.add_argument("--paper-dir", default=str(ps.PAPER_DIR_DEFAULT), help="shipped paper results (default: results/paper)")
    ap.add_argument("--out", default=str(ps.REPO / "tables"), help="output root (default: tables/); --source paper writes into <out>/paper/")
    ap.add_argument("--no-compile", action="store_true", help="do not run pdflatex on <out>/preview.tex")
    ap.add_argument("--quick", action="store_true", help="accepted for CLI uniformity (tables use whatever results exist)")
    args = ap.parse_args(argv)

    res = ps.Resolver(args.source, args.results_dir, args.paper_dir)
    out_root = Path(args.out)
    if not out_root.is_absolute():
        out_root = (Path.cwd() / out_root).resolve()
    out_dir = out_root / "paper" if args.source == "paper" else out_root
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"make_tables: source={args.source}  inputs={ps.rel(res.main_dir)}"
          + (f" (fallback {ps.rel(res.paper_dir)})" if args.source == "reproduced" else "") + f"  out={ps.rel(out_dir)}")
    data = build_all(res, args.paper_dir)
    renders = {
        "table1_estimation_time": (render_table1, data["table1"]),
        "table2_precompute_space": (render_table2, data["table2"]),
        "table3_q68_plans": (render_table3, data["table3"]),
    }
    for name, (fn, d) in renders.items():
        for vs in (False, True):
            p = out_dir / f"{name}{'_vs_paper' if vs else ''}.tex"
            p.write_text(fn(d, args.source, vs))
            print(f"wrote {ps.rel(p)}")
    for r in res.records:
        print(ps.fmt_record(r))
    # plain-text echo of Table 1/2 for the log
    t1 = data["table1"]
    print("Table 1 (ms)  [this run (paper)]")
    for est in T1_ROWS:
        print(f"  {ps.LABELS[est]:<12s} " + "  ".join(f"{b}: {t1_cell(t1['cells'][est][b], False)} ({t1_paper_cell(t1['paper'][est][b])})"
                                                      for b in BENCHES))
    t2 = data["table2"]
    print("Table 2 (s / MB)  [this run (paper)]")
    for est in T2_ROWS:
        cells = []
        for b in ("joblight", "stats", "sm"):
            t, s = t2["cells"][est][b]
            pv = t2["paper"][est][b]
            cells.append(f"{b}: {t.text()}/{s.text()} ({'/'.join(fmt_num(x, None) for x in pv) if pv else '-'})")
        print(f"  {ps.LABELS[est]:<12s} " + "  ".join(cells))
    label = ps.rel(res.repro_dir) if args.source == "reproduced" else "results/reproduced"
    pv = write_preview(out_root, label=label)
    print(f"wrote {ps.rel(pv)}")
    if not args.no_compile:
        ok, msg = compile_preview(out_root)
        if ok is False and (out_root / "table_optimized_vs_paper.tex").exists():
            # table_optimized_vs_paper.tex (make_table_optimized.py) may need other packages: keep the preview compilable
            print("pdflatex failed with table_optimized_vs_paper.tex included; retrying without it:\n" + msg)
            write_preview(out_root, include_optimized=False, label=label)
            ok, msg = compile_preview(out_root)
        print({True: "pdflatex OK: ", None: "pdflatex skipped: ", False: "pdflatex FAILED:\n"}[ok] + msg)
        if ok is False:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
